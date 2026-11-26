"""Verified root import never samples, and normal generation resumes its tiles."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from pokemon_mosaic.contextual import contextual_plan
from pokemon_mosaic.core import file_sha256, stable_seed
from pokemon_mosaic.generate import _cached_target, generate_mosaic
from pokemon_mosaic.prompts import resolve_tile_context
from pokemon_mosaic.release import canonical_sha256, completed_run, load_release
from scripts.verify_gallery import validate_run_identity, verify_run
from tests.test_generation import FakeBackend
from tests.test_release import fixture

try:
    from pokemon_mosaic.reuse import import_roots
except ImportError:
    import_roots = None


class ContextBatchBackend(FakeBackend):
    def sample_tiles(self, anchors, prompts, seeds, config, *, target_images=None, controls=None):
        return [super(ContextBatchBackend, self).sample_tile(anchor, prompt, seed, config)
                for anchor, prompt, seed in zip(anchors, prompts, seeds)]

    def decode(self, latent):
        image = Image.new('RGB', (64, 64))
        image.putdata([(x * 3, y * 3, int(latent.mean() * 90))
                       for y in range(64) for x in range(64)])
        return image


def inventory(directory):
    return {path.relative_to(directory).as_posix(): file_sha256(path)
            for path in directory.rglob('*') if path.is_file()}


class RootReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source_recipe = fixture(self.root)
        data = json.loads(self.source_recipe.read_text())
        data['pyramids'] = False
        data['config'].update(grid=2, child_grid=1, max_nodes=3, expansion_fraction=.5)
        plan = contextual_plan(['charizard', 'charmeleon', 'charmander'],
                               guidance_objective='rec709-luma')
        plan['tile_batching'] = {'version': 1, 'size': 4}
        data['prompts']['charizard'] = plan
        self.source_recipe.write_text(json.dumps(data))
        self.source = load_release(self.source_recipe, root=self.root)
        for _, method in self.source.pairs():
            self.generate(self.source, method)
        data = copy.deepcopy(data)
        data.update(name='nested16', output_root='artifacts/nested16', report_root='runs/nested16',
                    figure='docs/figures/nested16.jpg', site_output='web/nested16')
        data['config']['child_grid'] = 16
        self.destination_recipe = self.root / 'recipes/nested16.json'
        self.destination_recipe.write_text(json.dumps(data))
        self.destination = load_release(self.destination_recipe, root=self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def generate(self, release, method, backend=None):
        backend = backend or ContextBatchBackend()
        manifest = generate_mosaic(release.config(method), 'charizard', release.catalog,
            release.path('adapter'), release.run_path('charizard', method), backend=backend,
            pyramids=release.data.get('pyramids', True),
            target_cache=release.path('output_root') / '.target-cache',
            prompt_plan=release.data['prompts']['charizard'], release_sha256=release.sha256)
        return manifest, backend

    def importer(self, source=None, destination=None, method='bootstrap'):
        self.assertTrue(callable(import_roots), 'Verified root import API is missing')
        return import_roots(source or self.source, destination or self.destination,
                            'charizard', method)

    def modified_destination(self, mutate):
        data = copy.deepcopy(self.destination.data)
        mutate(data)
        self.destination_recipe.write_text(json.dumps(data))
        # Invalid model/revision must also be rejected at the API boundary.
        return replace(self.destination, data=data, sha256=canonical_sha256(data))

    def test_both_methods_preserve_root_bytes_then_resume_only_new_16_grid_children(self):
        source_bytes = inventory(self.source.path('output_root'))
        for method in ['bootstrap', 'guided']:
            with self.subTest(method=method):
                self.importer(method=method)
                source_directory = self.source.run_path('charizard', method)
                destination_directory = self.destination.run_path('charizard', method)
                partial, _ = validate_run_identity(destination_directory, 'charizard', method,
                    self.destination.catalog, self.destination.path('adapter'), self.destination.config(method),
                    pyramids=False, prompt_plan=self.destination.data['prompts']['charizard'],
                    release_sha256=self.destination.sha256)
                self.assertFalse(partial['complete'])
                self.assertEqual(partial['metrics'], {})
                self.assertEqual(list(partial['nodes']), ['root'])
                self.assertEqual(partial['nodes']['root']['selected_tiles'], [])
                self.assertIsNone(completed_run(self.destination, 'charizard', method))
                for tile in partial['nodes']['root']['tiles']:
                    self.assertIsNone(tile['child_id'])
                    self.assertEqual(tile['identity']['run_hash'], partial['run_hash'])
                    self.assertNotEqual(tile['identity']['run_hash'],
                        json.loads((source_directory / 'run.json').read_text())['run_hash'])
                    for role in ['image', 'latent']:
                        self.assertEqual((source_directory / tile[role]).read_bytes(),
                                         (destination_directory / tile[role]).read_bytes())
                for role in ['anchor', 'target', 'preview', 'mosaic']:
                    relative = partial['nodes']['root'][role]
                    self.assertEqual((source_directory / relative).read_bytes(),
                                     (destination_directory / relative).read_bytes())
                self.assertEqual([path.name for path in (destination_directory / 'nodes').iterdir()], ['root'])
                receipt = json.loads((destination_directory / 'root-reuse.json').read_text())
                self.assertEqual(receipt['source']['release_sha256'], self.source.sha256)
                self.assertEqual(receipt['source']['manifest_sha256'], file_sha256(source_directory / 'manifest.json'))
                self.assertEqual(receipt['destination']['release_sha256'], self.destination.sha256)
                self.assertEqual(receipt['imported_root_tiles'], 4)
                self.assertEqual(receipt['source']['verified_tiles'], 6)
                manifest, backend = self.generate(self.destination, method)
                self.assertEqual((backend.targets, backend.tiles), (0, 512))
                self.assertEqual((manifest['metrics']['resumed_tiles'], manifest['metrics']['generated_tiles']), (4, 512))
                self.assertEqual(manifest['metrics']['sampled_tiles'], 512)
                self.assertEqual(len(manifest['nodes']), 3)
                self.assertEqual([node['grid'] for node in manifest['nodes'].values()], [2, 16, 16])
                for tile in manifest['nodes']['root']['tiles']:
                    for role in ['image', 'latent']:
                        self.assertEqual((source_directory / tile[role]).read_bytes(),
                                         (destination_directory / tile[role]).read_bytes())
                verify_run(destination_directory, 'charizard', method, self.destination.catalog,
                    self.destination.path('adapter'), self.destination.config(method), pyramids=False,
                    prompt_plan=self.destination.data['prompts']['charizard'], release_sha256=self.destination.sha256)
        self.assertEqual(inventory(self.source.path('output_root')), source_bytes)

    def test_changed_inference_inputs_are_rejected_without_creating_output(self):
        changes = [
            lambda data: data['config'].update(strength=.8),
            lambda data: data['config'].update(steps=5),
            lambda data: data['config'].update(seed=43),
            lambda data: data['config'].update(grid=3),
            lambda data: data['config'].update(guidance_weight=.4),
            lambda data: data['config'].update(model='different-model'),
            lambda data: data['config'].update(revision='different-revision'),
            lambda data: data['prompts']['charizard']['species'].update(charmeleon='a changed subject'),
            lambda data: data['prompts']['charizard'].update(negative_prompt='changed negative'),
            lambda data: data['prompts']['charizard']['tile_batching'].update(size=2),
            lambda data: data['prompts']['charizard']['tile_context'].update(foreground_protection=.8),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index), self.assertRaises(ValueError):
                self.importer(destination=self.modified_destination(change))
            self.assertFalse(self.destination.path('output_root').exists())

    def test_corrupt_child_in_complete_donor_is_rejected(self):
        directory = self.source.run_path('charizard', 'bootstrap')
        manifest = json.loads((directory / 'manifest.json').read_text())
        child = next(node for node in manifest['nodes'].values() if node['parent_id'])
        (directory / child['tiles'][0]['image']).write_bytes(b'corrupt old child')
        with self.assertRaises((ValueError, OSError)):
            self.importer()
        self.assertFalse(self.destination.path('output_root').exists())

    def test_corrupt_root_sidecar_is_rejected_even_if_manifest_still_verifies(self):
        sidecar = self.source.run_path('charizard', 'bootstrap') / 'nodes/root/tiles/0_0.json'
        data = json.loads(sidecar.read_text())
        data['identity']['seed'] += 1
        sidecar.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.importer()
        self.assertFalse(self.destination.path('output_root').exists())

    def test_corrupt_shared_target_cache_is_rejected(self):
        cache = self.source.path('output_root') / '.target-cache'
        checkpoint = next(cache.glob('*.pt'))
        checkpoint.write_bytes(b'corrupt target')
        with self.assertRaises(ValueError):
            self.importer()
        self.assertFalse(self.destination.path('output_root').exists())

    def test_existing_destination_is_never_modified_even_when_empty(self):
        destination = self.destination.run_path('charizard', 'bootstrap')
        destination.mkdir(parents=True)
        with self.assertRaises(ValueError):
            self.importer()
        self.assertEqual(list(destination.iterdir()), [])
        (destination / 'owner.txt').write_text('belongs to another run')
        before = inventory(destination)
        with self.assertRaises(ValueError):
            self.importer()
        self.assertEqual(inventory(destination), before)

    def test_overlapping_source_and_destination_output_trees_are_rejected(self):
        for output in [self.source.data['output_root'], self.source.data['output_root'] + '/nested', 'artifacts']:
            with self.subTest(output=output):
                destination = self.modified_destination(lambda data: data.update(output_root=output))
                before = inventory(self.source.path('output_root'))
                with self.assertRaises(ValueError):
                    self.importer(destination=destination)
                self.assertEqual(inventory(self.source.path('output_root')), before)

    def test_symlink_donor_tile_is_rejected_without_modifying_source(self):
        directory = self.source.run_path('charizard', 'bootstrap')
        tile = directory / 'nodes/root/tiles/0_0.png'
        duplicate = directory / 'original.png'
        tile.rename(duplicate)
        tile.symlink_to(duplicate)
        before = inventory(self.source.path('output_root'))
        with self.assertRaises(ValueError):
            self.importer()
        self.assertEqual(inventory(self.source.path('output_root')), before)

    def test_cli_imports_only_the_selected_pair_without_loading_a_model(self):
        result = subprocess.run([sys.executable, '-m', 'pokemon_mosaic.reuse',
            '--root', str(self.root), '--source-recipe', str(self.source_recipe),
            '--destination-recipe', str(self.destination_recipe),
            '--species', 'charizard', '--method', 'guided'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report['imported_root_tiles'], report['pending_descendant_tiles']), (4, 512))
        self.assertTrue((self.destination.run_path('charizard', 'guided') / 'root-reuse.json').is_file())
        self.assertFalse(self.destination.run_path('charizard', 'bootstrap').exists())

    def test_conflicting_existing_destination_cache_is_preserved(self):
        cache = self.destination.path('output_root') / '.target-cache'
        cache.mkdir(parents=True)
        name = next((self.source.path('output_root') / '.target-cache').glob('*.pt')).name
        (cache / name).write_bytes(b'another cache owns this path')
        before = inventory(self.destination.path('output_root'))
        with self.assertRaises(ValueError):
            self.importer()
        self.assertEqual(inventory(self.destination.path('output_root')), before)

    def test_late_occupied_empty_destination_is_not_replaced(self):
        from pokemon_mosaic.reuse import _publish_directory
        destination = self.destination.run_path('charizard', 'bootstrap')
        def concurrent_owner(staged, target):
            target.mkdir()
            return _publish_directory(staged, target)
        with patch('pokemon_mosaic.reuse._publish_directory', side_effect=concurrent_owner):
            with self.assertRaises(ValueError):
                self.importer()
        self.assertTrue(destination.is_dir())
        self.assertEqual(list(destination.iterdir()), [])
        self.assertFalse(list(self.destination.path('output_root').glob('.root-import-*')))

    def test_failed_publish_does_not_remove_cache_files_replaced_by_another_owner(self):
        cache = self.destination.path('output_root') / '.target-cache'
        replacement = []
        def concurrent_owner(staged, target):
            checkpoint = next(cache.glob('*.pt'))
            raw = checkpoint.read_bytes()
            checkpoint.unlink()
            checkpoint.write_bytes(raw)
            replacement.append(checkpoint)
            raise OSError('synthetic publish failure')
        with patch('pokemon_mosaic.reuse._publish_directory', side_effect=concurrent_owner):
            with self.assertRaisesRegex(OSError, 'synthetic publish'):
                self.importer()
        self.assertTrue(replacement[0].is_file(), 'A replacement inode is owned by another writer')
        self.assertFalse(self.destination.run_path('charizard', 'bootstrap').exists())

    def test_failed_import_preserves_cache_already_adopted_by_a_published_import(self):
        from pokemon_mosaic.reuse import _publish_directory
        cache = self.destination.path('output_root') / '.target-cache'
        adopted = []
        first_publish = True
        def publish_second_import_first(staged, target):
            nonlocal first_publish
            if first_publish:
                first_publish = False
                # A has installed the cache. B accepts the identical existing
                # inode and publishes this same pair before A attempts rename.
                adopted.append(self.importer())
            return _publish_directory(staged, target)
        with patch('pokemon_mosaic.reuse._publish_directory', side_effect=publish_second_import_first):
            with self.assertRaisesRegex(ValueError, 'occupied'):
                self.importer()
        self.assertEqual(len(adopted), 1)
        directory = self.destination.run_path('charizard', 'bootstrap')
        self.assertEqual(json.loads((directory / 'root-reuse.json').read_text()), adopted[0])
        self.assertEqual(inventory(cache), adopted[0]['target_cache']['files'])
        self.assertFalse(list(self.destination.path('output_root').glob('.root-import-*')))
        backend = ContextBatchBackend()
        plan = self.destination.data['prompts']['charizard']
        _cached_target(backend, self.destination.config('bootstrap'), plan['species']['charizard'],
            adopted[0]['target_cache']['recipe']['seed'], self.destination.data['adapter_sha256'],
            cache, negative_prompt=plan['negative_prompt'])
        self.assertEqual(backend.targets, 0, 'A failing importer must not force B to sample its target again')

    def test_boolean_coordinate_donor_cannot_create_root_tiles_that_normal_generation_misses(self):
        directory = self.source.run_path('charizard', 'bootstrap')
        manifest_path = directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        node = manifest['nodes']['root']
        tile = node['tiles'][0]
        old_image, old_latent = directory / tile['image'], directory / tile['latent']
        old_sidecar = old_image.with_suffix('.json')
        tile['row'] = False
        base = 'nodes/root/tiles/False_0'
        tile['image'], tile['latent'] = base + '.png', base + '.pt'
        old_image.rename(directory / tile['image'])
        old_latent.rename(directory / tile['latent'])
        old_sidecar.unlink()
        tile['seed'] = stable_seed(42, 'root', 'tile', False, 0)
        tile['identity']['seed'] = tile['seed']
        with Image.open(directory / node['target']) as image:
            crop = image.convert('RGB').resize((128, 128), Image.Resampling.LANCZOS).crop((0, 0, 64, 64))
        tile['identity']['prompt'] = resolve_tile_context(self.source.data['prompts']['charizard'],
            'charmeleon', 42, 'root', False, 0, crop)['prompt']
        record = copy.deepcopy(tile)
        record['child_id'] = None
        (directory / (base + '.json')).write_text(json.dumps(record))
        manifest_path.write_text(json.dumps(manifest))
        # The stock verifier's isinstance(int) check accepts bool. Import has to
        # enforce the actual generator's integer coordinates and canonical paths.
        verify_run(directory, 'charizard', 'bootstrap', self.source.catalog,
            self.source.path('adapter'), self.source.config('bootstrap'), pyramids=False,
            prompt_plan=self.source.data['prompts']['charizard'], release_sha256=self.source.sha256)
        with self.assertRaises(ValueError):
            self.importer()
        self.assertFalse(self.destination.path('output_root').exists())


if __name__ == '__main__':
    unittest.main()
