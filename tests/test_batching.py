"""Fixed inference groups preserve tile seeds, guide math and saved anchors."""
import copy
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import DDIMScheduler

from pokemon_mosaic.core import MosaicConfig, file_sha256
from pokemon_mosaic.diffusion import DiffusionBackend
from pokemon_mosaic.generate import generate_mosaic, generation_recipe
from pokemon_mosaic.prompts import resolve_prompts, validate_prompt_plan
from scripts.verify_gallery import verify_run
from tests.test_generation import CATALOG, FakeBackend

PATH = ['charizard', 'charmeleon', 'charmander']


class CPUUNet:
    config = SimpleNamespace(in_channels=4)

    def __call__(self, value, timestep, *, encoder_hidden_states, return_dict):
        condition = encoder_hidden_states[:, 0, 0].reshape(-1, 1, 1, 1)
        return (value * .05 + condition * .01,)


class CPUVAE:
    def decode(self, clean, *, return_dict):
        return (F.interpolate(clean[:, :3], size=(64, 64), mode='bilinear', align_corners=False),)


def cpu_backend(config):
    backend = object.__new__(DiffusionBackend)
    backend.config, backend.device, backend.dtype = config, torch.device('cpu'), torch.float32
    backend.scale, backend.negative_prompt = 1., 'text'
    backend.prompt_cache, backend.guidance_losses = {}, []

    def encode(prompt, device, count, guidance, *, negative_prompt):
        return torch.full((1, 2, 1), len(prompt) / 100), torch.full((1, 2, 1), -.2)

    backend.pipe = SimpleNamespace(unet=CPUUNet(), vae=CPUVAE(),
        text_encoder=torch.nn.Identity(), encode_prompt=encode,
        scheduler=DDIMScheduler(num_train_timesteps=100, clip_sample=False))
    return backend


class GroupBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.groups = []

    def sample_tiles(self, anchors, prompts, seeds, config, *, target_images=None, controls=None):
        self.groups.append({'seeds': list(seeds), 'prompts': list(prompts),
                            'anchors': [value.clone() for value in anchors],
                            'targets': target_images, 'controls': controls})
        return [FakeBackend.sample_tile(self, anchor, prompt, seed, config)
                for anchor, prompt, seed in zip(anchors, prompts, seeds)]

    def sample_tile(self, *args, **kwargs):
        raise AssertionError('Opted-in groups must use sample_tiles')


class DriftingBackend(GroupBackend):
    """Different invocations may regenerate different valid guided outputs."""
    def __init__(self, delta=0, *, interrupt_child=False):
        super().__init__()
        self.delta, self.interrupt_child = delta, interrupt_child

    def _check_child(self, prompts):
        if self.interrupt_child and any('charmander' in prompt for prompt in prompts):
            raise RuntimeError('Interrupted child regeneration')

    def sample_tile(self, anchor, prompt, seed, config, **kwargs):
        self._check_child([prompt])
        return FakeBackend.sample_tile(self, anchor, prompt, seed, config, **kwargs) + self.delta

    def sample_tiles(self, anchors, prompts, seeds, config, **kwargs):
        self._check_child(prompts)
        return [value + self.delta for value in
                super().sample_tiles(anchors, prompts, seeds, config, **kwargs)]


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.adapter = self.root / 'adapter.safetensors'
        self.adapter.write_bytes(b'own weights')
        self.config = MosaicConfig(grid=2, child_grid=2, tile_size=64, steps=4,
                                   max_nodes=2, expansion_fraction=.25)
        self.plan = resolve_prompts('pokemon-v2', PATH)

    def tearDown(self):
        self.temporary.cleanup()

    def plan_for(self, size):
        plan = copy.deepcopy(self.plan)
        plan['tile_batching'] = {'version': 1, 'size': size}
        return plan

    def run_grouped(self, backend, *, size=2, config=None, name='grouped'):
        current = config or self.config
        return generate_mosaic(current, 'charizard', CATALOG, self.adapter,
            self.root / name / 'charizard' / current.method, backend=backend,
            pyramids=False, prompt_plan=self.plan_for(size))

    def test_literal_batch_plan_is_strictly_validated_before_model_work(self):
        for value in [None, {}, {'version': 2, 'size': 2}, {'version': 1, 'size': True},
                      {'version': 1, 'size': 0}, {'version': 1, 'size': 9},
                      {'version': 1, 'size': 2.}, {'version': 1, 'size': 2, 'extra': 1}]:
            plan = copy.deepcopy(self.plan)
            plan['tile_batching'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_prompt_plan(plan, PATH)

    def test_absent_batching_retains_default_recipe_and_legacy_sample_tile_calls(self):
        plain, digest = generation_recipe(self.config, 'charizard', CATALOG, file_sha256(self.adapter),
                                          pyramids=False, prompt_plan=self.plan)
        backend = FakeBackend()
        manifest = generate_mosaic(self.config, 'charizard', CATALOG, self.adapter,
            self.root / 'legacy', backend=backend, pyramids=False, prompt_plan=self.plan)
        self.assertEqual(manifest['run_hash'], digest)
        self.assertNotIn('tile_batching', plain['prompts'])
        self.assertEqual(backend.tiles, 8)
        single = FakeBackend()
        self.run_grouped(single, size=1, name='explicit-one')
        self.assertEqual(single.tiles, 8)

    def test_fixed_groups_roundtrip_and_all_valid_resume_skips_model_calls(self):
        backend = GroupBackend()
        manifest = self.run_grouped(backend)
        self.assertEqual([len(group['seeds']) for group in backend.groups], [2, 2, 2, 2])
        self.assertEqual(manifest['metrics'].get('sampled_tiles'), 8)
        self.assertEqual(manifest['metrics'].get('recomputed_cached_tiles'), 0)
        verify_run(self.root / 'grouped/charizard/bootstrap', 'charizard', 'bootstrap', CATALOG, self.adapter,
                   self.config, pyramids=False, prompt_plan=self.plan_for(2))
        child = next(node for node in manifest['nodes'].values() if node['parent_id'])
        parent_tile = next(tile for tile in manifest['nodes']['root']['tiles'] if tile['child_id'])
        self.assertEqual(child['anchor_sha256'], parent_tile['latent_sha256'])
        resumed = GroupBackend()
        manifest = self.run_grouped(resumed)
        self.assertEqual((resumed.targets, resumed.groups), (0, []))
        self.assertEqual(manifest['metrics'].get('sampled_tiles'), 0)
        self.assertEqual(manifest['metrics'].get('resumed_tiles'), 8)

    def test_corruption_recomputes_original_group_but_retains_valid_saved_members(self):
        initial = GroupBackend()
        self.run_grouped(initial)
        directory = self.root / 'grouped/charizard/bootstrap/nodes/root/tiles'
        retained = {name: (directory / name).read_bytes()
                    for name in ['0_0.pt', '0_0.png', '0_0.json']}
        (directory / '0_1.png').write_bytes(b'corrupt')
        resumed = GroupBackend()
        repaired = self.run_grouped(resumed)
        self.assertEqual(len(resumed.groups), 1)
        self.assertEqual(resumed.groups[0]['seeds'], initial.groups[0]['seeds'])
        self.assertEqual(resumed.groups[0]['prompts'], initial.groups[0]['prompts'])
        self.assertEqual(repaired['metrics'].get('sampled_tiles'), 2)
        self.assertEqual(repaired['metrics'].get('generated_tiles'), 1)
        self.assertEqual(repaired['metrics'].get('resumed_tiles'), 7)
        self.assertEqual(repaired['metrics'].get('recomputed_cached_tiles'), 1)
        self.assertTrue(all(torch.equal(a, b) for a, b in
                            zip(resumed.groups[0]['anchors'], initial.groups[0]['anchors'])))
        for name, raw in retained.items():
            self.assertEqual((directory / name).read_bytes(), raw)
        verify_run(self.root / 'grouped/charizard/bootstrap', 'charizard', 'bootstrap', CATALOG, self.adapter,
                   self.config, pyramids=False, prompt_plan=self.plan_for(2))

    def test_changed_selected_parent_regenerates_children_and_retains_valid_neighbors(self):
        config = replace(self.config, grid=4, method='guided', expansion_fraction=.0625)
        for size in [1, 4, 8]:
            with self.subTest(batch_size=size):
                name = f'changed-parent-{size}'
                directory = self.root / name / 'charizard/guided'
                initial = self.run_grouped(DriftingBackend(), size=size, config=config, name=name)
                selected = next(tile for tile in initial['nodes']['root']['tiles'] if tile['child_id'])
                old_child = initial['nodes'][selected['child_id']]
                retained = {}
                for tile in initial['nodes']['root']['tiles']:
                    if not tile['child_id']:
                        checkpoint = directory / tile['latent']
                        for path in [checkpoint, checkpoint.with_suffix('.png'), checkpoint.with_suffix('.json')]:
                            retained[path] = path.read_bytes()
                (directory / selected['image']).write_bytes(b'corrupt selected parent')

                repaired = self.run_grouped(DriftingBackend(.37), size=size, config=config, name=name)
                parent = next(tile for tile in repaired['nodes']['root']['tiles'] if tile['child_id'])
                child = repaired['nodes'][parent['child_id']]
                self.assertNotEqual(parent['latent_sha256'], selected['latent_sha256'])
                self.assertEqual(child['anchor_sha256'], parent['latent_sha256'])
                self.assertEqual((directory / child['target']).read_bytes(),
                                 (directory / parent['image']).read_bytes())
                self.assertEqual(len(child['tiles']), 4)
                for old, current in zip(old_child['tiles'], child['tiles']):
                    self.assertNotEqual(current['latent_sha256'], old['latent_sha256'])
                    self.assertNotEqual(current['identity']['anchor_sha256'], old['identity']['anchor_sha256'])
                for path, raw in retained.items():
                    self.assertEqual(path.read_bytes(), raw)
                self.assertEqual(repaired['metrics']['generated_tiles'], 5)
                verify_run(directory, 'charizard', 'guided', CATALOG, self.adapter,
                           config, pyramids=False, prompt_plan=self.plan_for(size))

                # A further backend drift cannot change any now-valid asset.
                resumed = DriftingBackend(.77)
                self.run_grouped(resumed, size=size, config=config, name=name)
                self.assertEqual((resumed.targets, resumed.tiles, resumed.groups), (0, 0, []))

    def test_interrupted_changed_parent_child_repair_stays_incomplete_then_recovers(self):
        config = replace(self.config, grid=4, method='guided', expansion_fraction=.0625)
        for size in [1, 4, 8]:
            with self.subTest(batch_size=size):
                name = f'interrupted-child-{size}'
                directory = self.root / name / 'charizard/guided'
                initial = self.run_grouped(DriftingBackend(), size=size, config=config, name=name)
                selected = next(tile for tile in initial['nodes']['root']['tiles'] if tile['child_id'])
                old_child = initial['nodes'][selected['child_id']]
                neighbors = {tile['image']: (directory / tile['image']).read_bytes()
                             for tile in initial['nodes']['root']['tiles'] if not tile['child_id']}
                (directory / selected['image']).write_bytes(b'corrupt selected parent')

                with self.assertRaisesRegex(RuntimeError, 'Interrupted child regeneration'):
                    self.run_grouped(DriftingBackend(.37, interrupt_child=True),
                                     size=size, config=config, name=name)
                partial = json.loads((directory / 'manifest.json').read_text())
                self.assertFalse(partial.get('complete'))
                repaired_parent = next(tile for tile in partial['nodes']['root']['tiles'] if tile['child_id'])
                self.assertNotEqual(repaired_parent['latent_sha256'], selected['latent_sha256'])
                with self.assertRaisesRegex(ValueError, 'not complete'):
                    verify_run(directory, 'charizard', 'guided', CATALOG, self.adapter,
                               config, pyramids=False, prompt_plan=self.plan_for(size))

                # Retain the repaired parent from the interrupted invocation,
                # even when subsequent child sampling drifts again.
                recovered = self.run_grouped(DriftingBackend(.91), size=size, config=config, name=name)
                parent = next(tile for tile in recovered['nodes']['root']['tiles'] if tile['child_id'])
                child = recovered['nodes'][parent['child_id']]
                self.assertEqual(parent['latent_sha256'], repaired_parent['latent_sha256'])
                self.assertEqual(child['anchor_sha256'], parent['latent_sha256'])
                self.assertEqual((directory / child['target']).read_bytes(),
                                 (directory / parent['image']).read_bytes())
                for old, current in zip(old_child['tiles'], child['tiles']):
                    self.assertNotEqual(current['latent_sha256'], old['latent_sha256'])
                for path, raw in neighbors.items():
                    self.assertEqual((directory / path).read_bytes(), raw)
                verify_run(directory, 'charizard', 'guided', CATALOG, self.adapter,
                           config, pyramids=False, prompt_plan=self.plan_for(size))

    def test_missing_member_does_not_shrink_group_or_shift_following_groups(self):
        initial = GroupBackend()
        self.run_grouped(initial)
        (self.root / 'grouped/charizard/bootstrap/nodes/root/tiles/1_1.pt').unlink()
        resumed = GroupBackend()
        self.run_grouped(resumed)
        self.assertEqual(len(resumed.groups), 1)
        self.assertEqual(resumed.groups[0]['seeds'], initial.groups[1]['seeds'])

    def test_changed_batch_size_rejects_old_outputs(self):
        self.run_grouped(GroupBackend())
        with self.assertRaisesRegex(ValueError, 'different configuration'):
            self.run_grouped(GroupBackend(), size=4)

    def test_nonsquare_batch_tail_is_fixed_and_guided_targets_remain_per_item(self):
        config = replace(self.config, grid=3, child_grid=1, method='guided')
        backend = GroupBackend()
        self.run_grouped(backend, size=4, config=config)
        self.assertEqual([len(group['seeds']) for group in backend.groups], [4, 4, 1, 1])
        self.assertTrue(all(image.size == (64, 64) for group in backend.groups
                            for image in group['targets']))
        verify_run(self.root / 'grouped/charizard/guided', 'charizard', 'guided', CATALOG, self.adapter,
                   config, pyramids=False, prompt_plan=self.plan_for(4))

    def test_batched_cfg_packs_all_negative_embeddings_before_positives(self):
        backend = cpu_backend(self.config)
        self.assertTrue(callable(getattr(backend, '_conditions', None)), 'Missing batched conditioning')
        prompts = ['short', 'longer prompt']
        actual = backend._conditions(prompts)
        expected = torch.cat([backend._condition(prompts[0])[:1], backend._condition(prompts[1])[:1],
                              backend._condition(prompts[0])[1:], backend._condition(prompts[1])[1:]])
        self.assertTrue(torch.equal(actual, expected))

    def test_cpu_batch_matches_singletons_with_original_per_item_guidance_and_noise(self):
        for method in ['bootstrap', 'guided']:
            config = replace(self.config, method=method, guidance_steps=2)
            batch = cpu_backend(config)
            self.assertTrue(callable(getattr(batch, 'sample_tiles', None)), 'Missing sample_tiles')
            anchors = [torch.full((1, 4, 8, 8), .1), torch.full((1, 4, 8, 8), 1.7)]
            prompts, seeds = ['red lizard', 'purple ghost'], [71, 999]
            images = [Image.new('RGB', (64, 64), 'white'), Image.new('RGB', (64, 64), 'black')]
            controls = [{'foreground_protection': .9}, {'foreground_protection': .2}]
            actual = batch.sample_tiles(anchors, prompts, seeds, config,
                                       target_images=images if method == 'guided' else None, controls=controls)
            expected = []
            for i in range(2):
                single = cpu_backend(config)
                expected.append(single.sample_tile(anchors[i], prompts[i], seeds[i], config,
                    target_image=images[i] if method == 'guided' else None, **controls[i]))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
            if method == 'guided':
                self.assertEqual(len(batch.guidance_losses), 4)

    def test_batch_backend_rejects_misaligned_inputs_before_scheduler_or_device_use(self):
        backend = object.__new__(DiffusionBackend)
        self.assertTrue(callable(getattr(backend, 'sample_tiles', None)), 'Missing sample_tiles')
        anchors = [torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 8, 8)]
        for prompts, seeds, images, controls in [(['one'], [1, 2], None, None),
            (['a', 'b'], [1], None, None), (['a', 'b'], [1, 2], [Image.new('RGB', (64, 64))], None),
            (['a', 'b'], [1, 2], None, [{'foreground_protection': True}, {}])]:
            with self.subTest(prompts=prompts, seeds=seeds), self.assertRaises(ValueError):
                backend.sample_tiles(anchors, prompts, seeds, self.config,
                                     target_images=images, controls=controls)

    def test_mixed_objectives_match_actual_singletons_and_change_luma_item(self):
        config = replace(self.config, method='guided', guidance_steps=2)
        anchors = [torch.full((1, 4, 8, 8), .1), torch.full((1, 4, 8, 8), 1.7)]
        prompts, seeds = ['red lizard', 'purple ghost'], [71, 999]
        images = [Image.new('RGB', (64, 64), 'white'), Image.new('RGB', (64, 64), 'black')]
        controls = [{'foreground_protection': .9, 'guidance_objective': 'rgb'},
                    {'foreground_protection': .2, 'guidance_objective': 'rec709-luma'}]
        batch = cpu_backend(config)
        actual = batch.sample_tiles(anchors, prompts, seeds, config, target_images=images, controls=controls)
        for i in range(2):
            single = cpu_backend(config).sample_tile(anchors[i], prompts[i], seeds[i], config,
                target_image=images[i], **controls[i])
            self.assertTrue(torch.equal(actual[i], single))
        rgb = cpu_backend(config).sample_tile(anchors[1], prompts[1], seeds[1], config,
            target_image=images[1], foreground_protection=.2)
        self.assertFalse(torch.equal(actual[1], rgb), 'Luma must alter the actual latent, not only metadata')
        self.assertEqual(len(batch.guidance_losses), 4)

    def test_singleton_batch_forwards_luma_and_default_rgb_is_bitwise_unchanged(self):
        config = replace(self.config, method='guided', guidance_steps=2)
        anchor = torch.full((1, 4, 8, 8), .1)
        target = Image.new('RGB', (64, 64), 'white')
        plain = cpu_backend(config).sample_tile(anchor, 'red lizard', 71, config, target_image=target)
        explicit = cpu_backend(config).sample_tile(anchor, 'red lizard', 71, config,
            target_image=target, guidance_objective='rgb')
        self.assertTrue(torch.equal(plain, explicit))
        single = cpu_backend(config).sample_tile(anchor, 'red lizard', 71, config,
            target_image=target, guidance_objective='rec709-luma')
        grouped = cpu_backend(config).sample_tiles([anchor], ['red lizard'], [71], config,
            target_images=[target], controls=[{'guidance_objective': 'rec709-luma'}])[0]
        self.assertTrue(torch.equal(single, grouped))
        self.assertFalse(torch.equal(grouped, plain))

    def test_unknown_objective_rejects_before_any_scheduler_or_device_state(self):
        backend = object.__new__(DiffusionBackend)
        anchor = torch.zeros(1, 4, 8, 8)
        for objective in ['unknown', None, True, 1, [], {}]:
            with self.subTest(objective=objective):
                with self.assertRaises(ValueError):
                    backend.sample_tile(anchor, 'red lizard', 71, self.config,
                                        guidance_objective=objective)
                for count in [1, 2]:
                    with self.assertRaises(ValueError):
                        backend.sample_tiles([anchor] * count, ['red lizard'] * count, [71] * count,
                            self.config, controls=[{'guidance_objective': objective}] * count)
                with self.assertRaises(ValueError):
                    backend._denoise(anchor, [], 'red lizard', self.config,
                                     guidance_objective=objective)
                with self.assertRaises(ValueError):
                    backend._guide(anchor, anchor, 1, anchor, self.config,
                                   guidance_objective=objective)

    def test_profiler_compares_actual_latents_and_validates_bounded_matched_groups(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.profile_batching'), 'Missing profile utility')
        from scripts.profile_batching import latent_difference, validate_profile_options
        reference = torch.zeros((1, 4, 8, 8))
        self.assertEqual(latent_difference(reference, reference),
                         {'equal': True, 'max_abs': 0., 'rms': 0.})
        self.assertEqual(latent_difference(torch.ones_like(reference), reference),
                         {'equal': False, 'max_abs': 1., 'rms': 1.})
        validate_profile_options([1, 2, 4], 2, [(6, 8), (6, 9), (10, 8), (10, 9)])
        for batches, repeats, coordinates in [([2, 4], 2, [(0, 0)] * 4),
            ([1, 9], 2, [(0, 0)]), ([1, 2], 1, [(0, 0), (0, 1)]),
            ([1, 4], 2, [(0, 0), (0, 1)]), ([1], 2, [(16, 0)]),
            ([1], 2, [(0, 0), (0, 0)])]:
            with self.subTest(batches=batches, repeats=repeats), self.assertRaises(ValueError):
                validate_profile_options(batches, repeats, coordinates)

    def test_profiler_prewarms_all_prompt_variants_before_timed_shapes(self):
        from scripts.profile_batching import profile
        events = []

        class ProfileBackend(FakeBackend):
            def __init__(self, *args, **kwargs):
                super().__init__()
            def _condition(self, prompt):
                events.append(('condition', prompt))
            def sample_tiles(self, anchors, prompts, seeds, config, **kwargs):
                events.append(('sample', list(prompts)))
                return [FakeBackend.sample_tile(self,a,p,s,config) for a,p,s in zip(anchors,prompts,seeds)]
            def decode(self, latent):
                return Image.new('RGB', (512, 512), (int(latent.mean()*100)%255, 40, 90))

        # Only CUDA/device/model execution is replaced. Actual generated-input
        # construction, profiling order, files, hashes and comparisons run.
        with patch('scripts.profile_batching.DiffusionBackend', ProfileBackend), patch.multiple(torch.cuda,
            is_available=lambda: True, empty_cache=lambda: None, synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 100,
            max_memory_reserved=lambda: 200):
            result = profile(self.adapter, self.root/'profile-cpu', methods=['bootstrap'],
                             batch_sizes=[1,2], coordinates=[(6,8),(10,8)], repeats=2)
        first_sample = next(i for i,event in enumerate(events) if event[0] == 'sample')
        warmed = {event[1] for event in events[:first_sample] if event[0] == 'condition'}
        self.assertEqual(warmed, {item['prompt'] for item in result['inputs']})
        self.assertTrue(result['complete'])
        self.assertTrue(all(tile['vs_singleton']['equal'] for row in result['results'] for tile in row['tiles']))

    def test_profiler_rejects_duplicate_methods_before_cuda_or_model_use(self):
        from scripts.profile_batching import profile
        with (patch('scripts.profile_batching.DiffusionBackend', side_effect=AssertionError('No model')),
              patch('torch.cuda.is_available', side_effect=AssertionError('No CUDA query'))):
            with self.assertRaises(ValueError):
                profile(self.adapter, self.root/'invalid-profile', methods=['bootstrap','bootstrap'])

    def test_profiler_stops_if_singleton_reference_cannot_fit(self):
        from scripts.profile_batching import profile

        class OOMBackend(FakeBackend):
            def __init__(self, *args, **kwargs):
                super().__init__()
            def _condition(self, prompt):
                pass
            def sample_tiles(self, *args, **kwargs):
                raise torch.cuda.OutOfMemoryError('CPU test of bounded OOM handling')
            def decode(self, latent):
                return Image.new('RGB', (512, 512), 'gray')

        output = self.root/'oom-profile'
        with patch('scripts.profile_batching.DiffusionBackend', OOMBackend), patch.multiple(torch.cuda,
            is_available=lambda: True, empty_cache=lambda: None):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                profile(self.adapter, output, methods=['bootstrap'],batch_sizes=[1,2])
        self.assertFalse(json.loads((output/'profile.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
