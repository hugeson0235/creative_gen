import hashlib
import inspect
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from pokemon_mosaic import train as training
from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, file_sha256


class ForegroundTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.image = self.root / 'image.png'
        self.mask = self.root / 'mask.png'
        Image.new('RGB', (512, 512), '#508040').save(self.image)
        mask = Image.new('L', (512, 512), 0)
        mask.paste(255, (0, 0, 256, 512))
        mask.save(self.mask)
        self.row = {'file_name': 'image.png', 'species': 'bulbasaur',
                    'text': 'Bulbasaur in a forest clearing',
                    'prepared_sha256': file_sha256(self.image),
                    'foreground_mask_file_name': 'mask.png',
                    'foreground_mask_sha256': file_sha256(self.mask)}
        self.metadata = self.root / 'metadata.jsonl'
        self.write_metadata()

    def tearDown(self):
        self.temporary.cleanup()

    def write_metadata(self):
        self.metadata.write_text(json.dumps(self.row) + '\n')

    def function(self, name):
        self.assertTrue(callable(getattr(training, name, None)), f'Missing {name}')
        return getattr(training, name)

    def config(self, weight=2):
        self.assertIn('foreground_weight', inspect.signature(training.TrainingConfig).parameters)
        return training.TrainingConfig(foreground_weight=weight)

    def rows(self):
        self.assertIn('foreground_weight', inspect.signature(training.load_training_rows).parameters)
        return training.load_training_rows(self.metadata, foreground_weight=2, resolution=512)

    def test_default_serialization_and_identity_are_exactly_legacy(self):
        serialize = self.function('training_config_dict')
        config = self.config(1)
        legacy = {'steps': 600, 'rank': 8, 'learning_rate': 1e-4, 'resolution': 512,
                  'accumulation': 1, 'seed': 2026, 'checkpoint_every': 100}
        self.assertEqual(asdict(config), legacy)
        self.assertEqual(serialize(config), legacy)
        expected = hashlib.sha256(json.dumps({'config': legacy,
            'metadata_sha256': file_sha256(self.metadata), 'model': MODEL_ID,
            'revision': MODEL_REVISION}, sort_keys=True).encode()).hexdigest()
        self.assertEqual(training.training_identity(config, self.metadata), expected)

    def test_nondefault_weight_is_serialized_and_changes_identity(self):
        serialize = self.function('training_config_dict')
        self.assertEqual(serialize(self.config())['foreground_weight'], 2)
        self.assertNotEqual(training.training_identity(self.config(), self.metadata),
                            training.training_identity(self.config(1), self.metadata))
        self.assertNotEqual(training.training_identity(self.config(3), self.metadata),
                            training.training_identity(self.config(2), self.metadata))
        round_trip = training.TrainingConfig(**serialize(self.config()))
        self.assertEqual(round_trip.foreground_weight, 2)

    def test_cli_float_and_api_integer_weight_have_the_same_identity(self):
        self.assertEqual(training.training_identity(self.config(2), self.metadata),
                         training.training_identity(self.config(2.), self.metadata))

    def test_default_identity_ignores_unused_mask_bytes(self):
        config = self.config(1)
        before = training.training_identity(config, self.metadata)
        Image.new('L', (512, 512), 255).save(self.mask)
        self.assertEqual(before, training.training_identity(config, self.metadata))

    def test_foreground_continuation_accepts_the_legacy_6300_step_parent(self):
        adapter = self.root / 'pytorch_lora_weights.safetensors'
        adapter.write_bytes(b'our-selected-6300-step-adapter')
        parent = {'status': 'complete', 'identity': 'actual-legacy-objective-identity',
                  'model': MODEL_ID, 'revision': MODEL_REVISION,
                  'config': asdict(training.TrainingConfig()),
                  'adapter_sha256': file_sha256(adapter),
                  'completed_steps': 1800, 'cumulative_steps': 6300}
        (self.root / 'training.json').write_text(json.dumps(parent))
        initial = training.initialization_record(adapter, self.config())
        self.assertEqual(initial['cumulative_steps'], 6300)
        self.assertEqual(training.cumulative_training_steps(6000, initial), 12300)

    def test_invalid_foreground_weights_are_rejected(self):
        for weight in [0, -1, .5, float('inf'), float('nan'), True, None, '2']:
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                self.config(weight).validate()

    def test_default_loss_matches_legacy_value_and_gradient_exactly(self):
        loss = self.function('denoising_loss')
        generator = torch.Generator().manual_seed(91)
        first = torch.randn((1, 4, 5, 7), generator=generator, requires_grad=True)
        second = first.detach().clone().requires_grad_(True)
        target = torch.randn((1, 4, 5, 7), generator=generator)
        expected = F.mse_loss(first.float(), target.float())
        actual = loss(second, target, foreground_weight=1)
        self.assertTrue(torch.equal(actual, expected))
        expected.backward(); actual.backward()
        self.assertTrue(torch.equal(first.grad, second.grad))

    def test_normalized_weighted_loss_has_two_to_one_pixel_influence(self):
        loss = self.function('denoising_loss')
        prediction = torch.tensor([[[[2., 1.]]]])
        target = torch.zeros_like(prediction)
        mask = torch.tensor([[[[1., 0.]]]])
        self.assertAlmostEqual(float(loss(prediction, target, foreground_mask=mask,
                                          foreground_weight=2)), 3.)
        equal_errors = torch.ones((1, 4, 1, 2), requires_grad=True)
        value = loss(equal_errors, torch.zeros_like(equal_errors), foreground_mask=mask,
                     foreground_weight=2)
        value.backward()
        self.assertAlmostEqual(float(equal_errors.grad[0, 0, 0, 0] /
                                     equal_errors.grad[0, 0, 0, 1]), 2.)

    def test_empty_full_and_soft_alpha_masks_are_valid(self):
        loss = self.function('denoising_loss')
        prediction = torch.tensor([[[[2., 1.]], [[0., 3.]]]])
        target = torch.zeros_like(prediction)
        for fill in [0., 1., .5]:
            with self.subTest(alpha=fill):
                actual = loss(prediction, target, foreground_mask=torch.full((1, 1, 1, 2), fill),
                              foreground_weight=2)
                torch.testing.assert_close(actual, F.mse_loss(prediction, target))

    def test_weighted_loss_rejects_missing_invalid_or_misaligned_masks(self):
        loss = self.function('denoising_loss')
        prediction = torch.zeros((1, 4, 2, 2))
        for mask in [None, torch.zeros((1, 1, 3, 2)), torch.zeros((1, 4, 2, 2)),
                     torch.full((1, 1, 2, 2), -1.), torch.full((1, 1, 2, 2), 1.1),
                     torch.full((1, 1, 2, 2), float('nan'))]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                loss(prediction, prediction, foreground_mask=mask, foreground_weight=2)

    def test_weighted_rows_validate_mask_hash_dimensions_and_luminance_mode(self):
        row = self.rows()[0]
        self.assertEqual(row['foreground_mask_path'], str(self.mask.resolve()))
        self.assertEqual(row['verified_foreground_mask_sha256'], file_sha256(self.mask))
        for dimensions, mode in [((256, 512), 'L'), ((512, 512), 'RGB')]:
            Image.new(mode, dimensions).save(self.mask)
            self.row['foreground_mask_sha256'] = file_sha256(self.mask)
            self.write_metadata()
            with self.subTest(dimensions=dimensions, mode=mode), self.assertRaises(ValueError):
                self.rows()

    def test_weighted_rows_require_declared_mask_and_reject_mutated_bytes(self):
        for field in ['foreground_mask_file_name', 'foreground_mask_sha256']:
            old = self.row.pop(field)
            self.write_metadata()
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.rows()
            self.row[field] = old
        self.write_metadata()
        Image.new('L', (512, 512), 255).save(self.mask)
        with self.assertRaisesRegex(ValueError, 'hash|SHA256'):
            self.rows()
        with self.assertRaisesRegex(ValueError, 'hash|SHA256'):
            training.training_identity(self.config(), self.metadata)

    def test_weighted_rows_reject_escaping_and_symlink_mask_paths(self):
        for path in ['../mask.png', str(self.mask.resolve())]:
            self.row['foreground_mask_file_name'] = path
            self.write_metadata()
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.rows()
        alias = self.root / 'alias.png'
        alias.symlink_to(self.mask)
        self.row['foreground_mask_file_name'] = 'alias.png'
        self.write_metadata()
        with self.assertRaises(ValueError):
            self.rows()

    def test_weighted_rows_require_image_resolution_to_match_mask_canvas(self):
        Image.new('RGB', (256, 512)).save(self.image)
        self.row['prepared_sha256'] = file_sha256(self.image)
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, 'dimension|resolution|size'):
            self.rows()

    def test_mask_is_rechecked_after_preflight_and_flipped_before_downsampling(self):
        load_mask = self.function('load_foreground_mask')
        make_latent = self.function('latent_foreground_mask')
        row = self.rows()[0]
        mask = load_mask(row, resolution=512)
        ordinary = make_latent(mask, (64, 64), flipped=False)
        flipped = make_latent(mask, (64, 64), flipped=True)
        self.assertEqual(tuple(ordinary.shape), (1, 1, 64, 64))
        self.assertEqual(ordinary.dtype, torch.float32)
        self.assertTrue(torch.equal(flipped, ordinary.flip(-1)))
        self.assertTrue(torch.all(ordinary[..., :32] == 1))
        self.assertTrue(torch.all(ordinary[..., 32:] == 0))
        Image.new('L', (512, 512), 255).save(self.mask)
        with self.assertRaisesRegex(ValueError, 'hash|SHA256'):
            load_mask(row, resolution=512)

    def test_mask_downsampling_preserves_soft_alpha_coverage(self):
        make_latent = self.function('latent_foreground_mask')
        mask = Image.new('L', (8, 8), 0)
        mask.paste(255, (0, 0, 3, 8))
        actual = make_latent(mask, (1, 1), flipped=False)
        self.assertAlmostEqual(float(actual), 3 / 8)

    def test_resume_rejects_changed_objective_and_changed_mask(self):
        config = self.config()
        checkpoint = self.root / 'state.pt'
        torch.save({'identity': training.training_identity(config, self.metadata), 'step': 100}, checkpoint)
        self.assertEqual(training.load_resume_state(checkpoint, config, self.metadata)['step'], 100)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            training.load_resume_state(checkpoint, self.config(1), self.metadata)
        Image.new('L', (512, 512), 255).save(self.mask)
        with self.assertRaisesRegex(ValueError, 'hash|SHA256'):
            training.load_resume_state(checkpoint, config, self.metadata)

    def test_objective_record_is_explicit_and_versioned(self):
        objective = self.function('training_objective')
        weighted = objective(self.config())
        self.assertEqual(weighted['foreground_weight'], 2)
        self.assertEqual(weighted['background_weight'], 1)
        self.assertEqual(weighted['version'], 1)
        self.assertIn('normalization', weighted)
        self.assertNotEqual(weighted, objective(self.config(1)))


if __name__ == '__main__':
    unittest.main()
