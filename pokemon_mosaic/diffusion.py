"""Original SD2 components with DDIM tile sampling; no image-reference adapters."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def guidance_target_tensor(image, device='cpu'):
    """Actual generated node-pixel crop in the original VAE's [-1, 1] range."""
    import numpy as np
    array = np.array(image.convert('RGB'), dtype=np.float32, copy=True)
    return (torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
            .div(127.5).sub(1).to(device=device)).detach()


def tensor_sha256(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def predicted_clean(noisy, prediction, alpha_bar, prediction_type):
    """DDIM's x0 conversion, preserving autograd for input-latent guidance."""
    alpha = torch.as_tensor(alpha_bar, device=noisy.device, dtype=noisy.dtype)
    if prediction_type == 'epsilon':
        return (noisy - (1-alpha).sqrt() * prediction) / alpha.sqrt()
    if prediction_type == 'v_prediction':
        return alpha.sqrt() * noisy - (1-alpha).sqrt() * prediction
    if prediction_type == 'sample':
        return prediction
    raise ValueError(f'Unsupported scheduler prediction_type: {prediction_type}')


def retained_timesteps(timesteps, steps, strength):
    retained = min(int(steps * strength), steps)
    if retained < 1:
        raise ValueError('strength retains no denoising steps')
    return timesteps[steps-retained:]


def gaussian_pyramid_loss(image, target):
    """Coarse color/layout loss: Gaussian blur followed by dyadic downsampling."""
    if image.shape != target.shape:
        raise ValueError('Guidance image and target shapes must match')
    x, y = image.float(), target.float()
    kernel = torch.tensor([1., 4., 6., 4., 1.], device=x.device)
    kernel = (kernel[:, None] * kernel[None, :]) / 256
    kernel = kernel[None, None].expand(x.shape[1], 1, 5, 5)
    # Ignore fine anatomy: compare at 1/8, 1/16, and 1/32 resolutions.
    losses = []
    for level in range(5):
        if min(x.shape[-2:]) < 4:
            break
        x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode='replicate'), kernel,
                     stride=2, groups=x.shape[1])
        y = F.conv2d(F.pad(y, (2, 2, 2, 2), mode='replicate'), kernel,
                     stride=2, groups=y.shape[1])
        if level >= 2:
            losses.append(F.mse_loss(x, y))
    if not losses:
        return F.mse_loss(x, y)
    return torch.stack(losses).mean()


def _validate_guidance_objective(objective):
    if not isinstance(objective,str) or objective not in ('rgb','rec709-luma'):
        raise ValueError('guidance_objective must be rgb or rec709-luma')


def _objective_loss(image, target, guidance_objective):
    if guidance_objective == 'rgb':
        return gaussian_pyramid_loss(image, target)
    if image.shape != target.shape or image.ndim != 4 or image.shape[1] != 3:
        raise ValueError('Rec709 projection requires aligned three-channel NCHW tensors')
    # Decoded [-1,1] channel proxy, matching the audited experiment exactly;
    # no inverse gamma, clamp, normalization, or additional loss factor.
    weights = image.new_tensor((.2126,.7152,.0722)).view(1,3,1,1)
    actual = (image * weights).sum(dim=1,keepdim=True).expand(-1,3,-1,-1)
    desired = (target * weights).sum(dim=1,keepdim=True).expand(-1,3,-1,-1)
    return gaussian_pyramid_loss(actual, desired)


def protected_guidance_loss(image, target, protection=0, *, guidance_objective='rgb'):
    """Attenuate central-subject gradients; original VAE only, no segmentation model."""
    _validate_guidance_objective(guidance_objective)
    if protection == 0:
        return _objective_loss(image, target, guidance_objective)
    if type(protection) not in (int,float) or not 0 <= protection <= 1:
        raise ValueError('Invalid foreground protection')
    y = torch.linspace(-1,1,image.shape[-2],device=image.device)
    x = torch.linspace(-1,1,image.shape[-1],device=image.device)
    center = torch.exp(-((y[:,None]/.65)**4 + (x[None,:]/.60)**4))
    weight = 1 - protection * center[None,None]
    attenuated = image * weight + image.detach() * (1-weight)
    return _objective_loss(attenuated, target, guidance_objective)


class DiffusionBackend:
    """One GPU pipeline with optional UNet batches and serial per-item VAE work."""
    def __init__(self, config, adapter: Path, device='cuda', *, negative_prompt=None):
        from diffusers import DDIMScheduler, StableDiffusionPipeline
        config.validate()
        self.config = config
        self.negative_prompt = negative_prompt if negative_prompt is not None else 'text, watermark, signature, cropped, malformed, blurry'
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.pipe = StableDiffusionPipeline.from_pretrained(
            config.model, revision=config.revision, variant='fp16',
            torch_dtype=self.dtype, safety_checker=None, requires_safety_checker=False,
        )
        adapter = Path(adapter)
        self.pipe.load_lora_weights(str(adapter.parent if adapter.is_file() else adapter),
                                    **({'weight_name': adapter.name} if adapter.is_file() else {}))
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.to(self.device)
        # Original VAE, float32 for stable decoding and image-space derivatives.
        self.pipe.vae.to(dtype=torch.float32)
        for module in (self.pipe.unet, self.pipe.vae, self.pipe.text_encoder):
            module.eval()
            module.requires_grad_(False)
        self.pipe.set_progress_bar_config(disable=True)
        self.scale = float(self.pipe.vae.config.scaling_factor)
        self.prompt_cache = {}
        self.guidance_losses = []
        self.timesteps = []
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def _noise(self, shape, seed):
        # CPU RNG stream is independent of CUDA tile scheduling.
        generator = torch.Generator(device='cpu').manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device, self.dtype)

    def _condition(self, prompt):
        key = (prompt, self.negative_prompt)
        if key not in self.prompt_cache:
            self.pipe.text_encoder.to(self.device)
            with torch.no_grad():
                positive, negative = self.pipe.encode_prompt(
                    prompt, self.device, 1, True,
                    negative_prompt=self.negative_prompt,
                )
            self.prompt_cache[key] = torch.cat([negative, positive]).detach().cpu()
            self.pipe.text_encoder.to('cpu')
        return self.prompt_cache[key].to(self.device)

    def _predict(self, latent, timestep, condition, guidance):
        with torch.no_grad():
            model_input = torch.cat([latent, latent])
            model_input = self.pipe.scheduler.scale_model_input(model_input, timestep)
            unconditioned, conditioned = self.pipe.unet(
                model_input, timestep, encoder_hidden_states=condition, return_dict=False,
            )[0].chunk(2)
            return unconditioned + guidance * (conditioned-unconditioned)

    def _conditions(self, prompts):
        # _predict doubles latents as [all unconditional, all conditional].
        pairs = [self._condition(prompt) for prompt in prompts]
        return torch.cat([pair[:1] for pair in pairs] + [pair[1:] for pair in pairs])

    def _guide(self, latent, prediction, timestep, target, config, foreground_protection=0,
               guidance_objective='rgb'):
        _validate_guidance_objective(guidance_objective)
        # Stop-gradient score approximation bounds memory: gradients traverse x0
        # conversion and the original VAE, not the frozen UNet's activation graph.
        with torch.enable_grad():
            variable = latent.detach().float().requires_grad_(True)
            alpha = self.pipe.scheduler.alphas_cumprod[int(timestep)].to(self.device)
            clean = predicted_clean(variable, prediction.detach().float(), alpha,
                                    self.pipe.scheduler.config.prediction_type)
            image = self.pipe.vae.decode(clean/self.scale, return_dict=False)[0]
            loss = protected_guidance_loss(image, target, foreground_protection,
                                           guidance_objective=guidance_objective)
            gradient, = torch.autograd.grad(loss, variable)
            if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite image guidance loss/gradient')
            self.guidance_losses.append(float(loss.detach()))
            rms = gradient.square().mean().sqrt().clamp_min(1e-8)
            update = (gradient/rms).clamp(-3, 3)
            step = config.guidance_weight * float((1-alpha).sqrt()) * .05
            update = (step * update).clamp(-.2, .2)
            guided = variable.detach() - update.detach()
        return guided.to(self.dtype)

    def _denoise(self, latent, timesteps, prompt, config, target=None, foreground_protection=0,
                 guidance_objective='rgb'):
        _validate_guidance_objective(guidance_objective)
        condition = self._condition(prompt)
        self.timesteps = [int(t) for t in timesteps]
        for index, timestep in enumerate(timesteps):
            prediction = self._predict(latent, timestep, condition, config.guidance)
            if (target is not None and config.method == 'guided' and
                    config.guidance_weight > 0 and index < config.guidance_steps):
                latent = self._guide(latent, prediction, timestep, target, config,
                                     foreground_protection, guidance_objective)
                prediction = self._predict(latent, timestep, condition, config.guidance)
            with torch.no_grad():
                latent = self.pipe.scheduler.step(prediction, timestep, latent, eta=0,
                                                  return_dict=False)[0]
            if not torch.isfinite(latent).all():
                raise FloatingPointError('Nonfinite diffusion latent')
        return latent.detach().float().cpu()

    def sample_target(self, prompt, seed):
        self.pipe.scheduler.set_timesteps(self.config.steps, device=self.device)
        size = self.config.tile_size // self.pipe.vae_scale_factor
        latent = self._noise((1, self.pipe.unet.config.in_channels, size, size), seed)
        latent *= self.pipe.scheduler.init_noise_sigma
        return self._denoise(latent, self.pipe.scheduler.timesteps, prompt, self.config)

    def sample_tile(self, anchor, prompt, seed, config, *, target_image=None, foreground_protection=0,
                     guidance_objective='rgb'):
        _validate_guidance_objective(guidance_objective)
        if config.method == 'guided' and target_image is None:
            raise ValueError('Guided sampling requires target_image from the actual generated node pixels')
        if target_image is not None and target_image.size != (config.tile_size, config.tile_size):
            raise ValueError('target_image must match the configured native tile size')
        self.pipe.scheduler.set_timesteps(config.steps, device=self.device)
        times = retained_timesteps(self.pipe.scheduler.timesteps, config.steps, config.strength)
        clean = anchor.to(self.device, self.dtype)
        noise = self._noise(clean.shape, seed)
        latent = self.pipe.scheduler.add_noise(clean, noise, times[:1])
        target = None
        if config.method == 'guided' and config.guidance_weight > 0:
            target = guidance_target_tensor(target_image, self.device)
        return self._denoise(latent, times, prompt, config, target, foreground_protection,
                             guidance_objective)

    def sample_tiles(self, anchors, prompts, seeds, config, *, target_images=None, controls=None):
        """Batch only UNet/DDIM; preserve singleton noise and VAE guide math."""
        config.validate()
        count = len(anchors)
        if not 1 <= count <= 8 or len(prompts) != count or len(seeds) != count:
            raise ValueError('Batches require 1..8 aligned anchors, prompts and seeds')
        if any(not isinstance(prompt,str) or not prompt.strip() for prompt in prompts):
            raise ValueError('Every batched tile needs a nonempty prompt')
        if any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds):
            raise ValueError('Every batched tile needs a valid independent seed')
        controls = [{} for _ in anchors] if controls is None else controls
        if len(controls) != count or any(not isinstance(control,dict) or
            set(control)-{'foreground_protection','guidance_objective'} for control in controls):
            raise ValueError('Batched controls must align and contain supported guidance controls')
        for control in controls:
            _validate_guidance_objective(control.get('guidance_objective','rgb'))
            value = control.get('foreground_protection',0)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid batched foreground_protection')
        if any(not isinstance(anchor,torch.Tensor) or anchor.ndim != 4 or anchor.shape[0] != 1
               or anchor.shape != anchors[0].shape or not torch.isfinite(anchor).all() for anchor in anchors):
            raise ValueError('Batched tile anchors must be finite aligned singleton NCHW tensors')
        if target_images is not None and (len(target_images) != count or any(
            image is None or image.size != (config.tile_size,config.tile_size) for image in target_images)):
            raise ValueError('target_images must align with the native tile dimensions')
        if config.method == 'guided' and target_images is None:
            raise ValueError('Guided batched sampling requires actual target_images')
        if count == 1:
            kwargs = dict(controls[0])
            if target_images is not None:
                kwargs['target_image'] = target_images[0]
            return [self.sample_tile(anchors[0],prompts[0],seeds[0],config,**kwargs)]
        self.pipe.scheduler.set_timesteps(config.steps,device=self.device)
        times = retained_timesteps(self.pipe.scheduler.timesteps,config.steps,config.strength)
        clean = torch.cat([anchor.to(self.device,self.dtype) for anchor in anchors])
        # Keep each seed's original singleton RNG shape, then concatenate.
        noise = torch.cat([self._noise(anchor.shape,seed) for anchor,seed in zip(anchors,seeds)])
        latent = self.pipe.scheduler.add_noise(clean,noise,times[:1])
        condition = self._conditions(prompts)
        targets = ([guidance_target_tensor(image,self.device) for image in target_images]
                   if config.method == 'guided' and config.guidance_weight > 0 else None)
        self.timesteps = [int(t) for t in times]
        for index,timestep in enumerate(times):
            prediction = self._predict(latent,timestep,condition,config.guidance)
            if targets is not None and index < config.guidance_steps:
                # Each loss and RMS sees precisely one sample, as in _denoise.
                latent = torch.cat([self._guide(latent[i:i+1],prediction[i:i+1],timestep,
                    targets[i],config,controls[i].get('foreground_protection',0),
                    controls[i].get('guidance_objective','rgb')) for i in range(count)])
                prediction = self._predict(latent,timestep,condition,config.guidance)
            with torch.no_grad():
                latent = self.pipe.scheduler.step(prediction,timestep,latent,eta=0,return_dict=False)[0]
            if not torch.isfinite(latent).all():
                raise FloatingPointError('Nonfinite batched diffusion latent')
        return [latent[i:i+1].detach().float().cpu() for i in range(count)]

    def decode(self, latent):
        from PIL import Image
        with torch.no_grad():
            image = self.pipe.vae.decode(latent.to(self.device, torch.float32)/self.scale,
                                         return_dict=False)[0]
            image = (image.float().div(2).add(.5).clamp(0, 1)[0]
                     .permute(1, 2, 0).cpu().numpy())
        return Image.fromarray((image*255).round().astype('uint8'))

    def metrics(self):
        result = {'scheduler': dict(self.pipe.scheduler.config), 'timesteps': self.timesteps,
                  'guidance_loss': self.guidance_losses,
                  'guidance_target': 'actual generated node pixel image resized globally then cropped',
                  'guidance_gradient': 'stop-gradient UNet score; differentiate x0 and original VAE'}
        if self.device.type == 'cuda':
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return result
