import unittest
import torch
from pokemon_mosaic.diffusion import predicted_clean, retained_timesteps, gaussian_pyramid_loss


class DiffusionMathTests(unittest.TestCase):
    def test_epsilon_and_velocity_recover_same_clean(self):
        clean = torch.tensor([[[[0.2, -0.8], [1.1, 0.0]]]])
        noise = torch.tensor([[[[-0.1, 0.6], [0.4, -0.9]]]])
        alpha = torch.tensor(0.35)
        noisy = alpha.sqrt() * clean + (1-alpha).sqrt() * noise
        velocity = alpha.sqrt() * noise - (1-alpha).sqrt() * clean
        self.assertTrue(torch.allclose(predicted_clean(noisy, noise, alpha, 'epsilon'), clean, atol=1e-6))
        self.assertTrue(torch.allclose(predicted_clean(noisy, velocity, alpha, 'v_prediction'), clean, atol=1e-6))
        with self.assertRaises(ValueError):
            predicted_clean(noisy, noise, alpha, 'unknown')

    def test_suffix_matches_strength_rounding(self):
        times = torch.arange(980, -1, -20)
        self.assertTrue(torch.equal(retained_timesteps(times, 50, .6), times[20:]))
        with self.assertRaises(ValueError):
            retained_timesteps(times, 50, .001)

    def test_guidance_loss_has_finite_input_gradient(self):
        image = torch.rand(1, 3, 64, 64, requires_grad=True)
        target = torch.zeros_like(image)
        loss = gaussian_pyramid_loss(image, target)
        gradient, = torch.autograd.grad(loss, image)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)
        self.assertAlmostEqual(float(gaussian_pyramid_loss(target, target)), 0.0)

class ActualSchedulerTests(unittest.TestCase):
    def test_conversion_agrees_with_ddim_for_both_prediction_types(self):
        from diffusers import DDIMScheduler
        generator = torch.Generator().manual_seed(67)
        clean = torch.randn((1, 4, 8, 8), generator=generator)
        noise = torch.randn(clean.shape, generator=generator)
        for prediction_type in ('epsilon', 'v_prediction'):
            scheduler = DDIMScheduler(prediction_type=prediction_type, clip_sample=False)
            scheduler.set_timesteps(20)
            times = retained_timesteps(scheduler.timesteps, 20, .65)
            timestep = times[0]
            noisy = scheduler.add_noise(clean, noise, times[:1])
            alpha = scheduler.alphas_cumprod[timestep]
            prediction = noise if prediction_type == 'epsilon' else scheduler.get_velocity(clean, noise, times[:1])
            self.assertTrue(torch.allclose(predicted_clean(noisy, prediction, alpha, prediction_type), clean, atol=1e-5))
            result = scheduler.step(prediction, timestep, noisy, eta=0)
            self.assertTrue(torch.allclose(result.pred_original_sample, clean, atol=1e-5))

class PixelGuidanceTargetTests(unittest.TestCase):
    def test_rgb_target_normalization(self):
        from PIL import Image
        from pokemon_mosaic.diffusion import guidance_target_tensor
        image = Image.new('RGB', (2, 1))
        image.putdata([(0, 127, 255), (255, 0, 127)])
        target = guidance_target_tensor(image)
        self.assertEqual(tuple(target.shape), (1, 3, 1, 2))
        self.assertEqual(target.dtype, torch.float32)
        self.assertAlmostEqual(float(target[0, 0, 0, 0]), -1.)
        self.assertAlmostEqual(float(target[0, 2, 0, 0]), 1.)
        self.assertAlmostEqual(float(target[0, 1, 0, 0]), 127/127.5-1, places=6)
        self.assertFalse(target.requires_grad)

    def test_guided_sampler_requires_actual_pixel_target(self):
        from pokemon_mosaic.diffusion import DiffusionBackend
        from pokemon_mosaic.core import MosaicConfig
        # Validation must happen before loading/using any scheduler or GPU state.
        backend = DiffusionBackend.__new__(DiffusionBackend)
        with self.assertRaisesRegex(ValueError, 'target_image'):
            backend.sample_tile(torch.zeros(1, 4, 8, 8), 'charmeleon', 2,
                                MosaicConfig(method='guided'))
