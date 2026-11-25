import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import torch
from PIL import Image
from pokemon_mosaic.core import MosaicConfig
from pokemon_mosaic.generate import generate_mosaic, select_expansions
from pokemon_mosaic.diffusion import tensor_sha256


CATALOG = {'schema_version': 1, 'species': [
    {'name': 'charizard', 'predecessor': 'charmeleon'},
    {'name': 'charmeleon', 'predecessor': 'charmander'},
    {'name': 'charmander', 'predecessor': None},
]}


class FakeBackend:
    def __init__(self):
        self.targets = 0
        self.tiles = 0
    def sample_target(self, prompt, seed):
        self.targets += 1
        return torch.full((1, 4, 8, 8), (seed % 97) / 97)
    def sample_tile(self, anchor, prompt, seed, config):
        self.tiles += 1
        return anchor * .8 + ((seed % 71) / 71) * .2
    def decode(self, latent):
        return Image.new('RGB', (64, 64), (int(latent.mean()*100)%255, 40, 90))


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter = self.root / 'adapter.safetensors'
        self.adapter.write_bytes(b'team-trained-weights')
        self.config = MosaicConfig(grid=2, tile_size=64, steps=4, max_nodes=2, expansion_fraction=.25)
    def tearDown(self):
        self.temp.cleanup()
    def run_generation(self, backend, output='run', config=None, species='charizard'):
        return generate_mosaic(config or self.config, species, CATALOG, self.adapter,
                               self.root/output, backend=backend, pyramids=False)
    def test_sparse_recursion_anchor_and_resume(self):
        backend = FakeBackend()
        manifest = self.run_generation(backend)
        self.assertEqual(len(manifest['nodes']), 2)
        root = manifest['nodes']['root']
        child = next(n for n in manifest['nodes'].values() if n['parent_id'])
        self.assertEqual(child['tile_species'], 'charmander')
        tile = next(t for t in root['tiles'] if t['child_id'])
        self.assertEqual(child['anchor_sha256'], tile['latent_sha256'])
        self.assertEqual(child['parent_tile'], [tile['row'], tile['col']])
        self.assertEqual((root['width'], root['height'], root['grid']), (128, 128, 2))
        self.assertEqual(backend.tiles, 8)
        resumed = FakeBackend()
        self.run_generation(resumed)
        self.assertEqual((resumed.targets, resumed.tiles), (0, 0))
        # Corrupted checkpoint is not silently accepted.
        (self.root/'run'/tile['latent']).write_bytes(b'corrupt')
        self.run_generation(resumed)
        self.assertGreater(resumed.tiles, 0)
    def test_both_methods_share_target_and_base_species_stop(self):
        first = FakeBackend()
        a = self.run_generation(first, 'bootstrap')
        second = FakeBackend()
        b = self.run_generation(second, 'guided', replace(self.config, method='guided'))
        self.assertEqual(second.targets, 0)
        self.assertEqual(a['nodes']['root']['anchor_sha256'], b['nodes']['root']['anchor_sha256'])
        leaf = self.run_generation(FakeBackend(), 'leaf', species='charmander')
        self.assertEqual(len(leaf['nodes']), 1)
        self.assertEqual(leaf['nodes']['root']['tiles'], [])
    def test_changed_config_rejected_and_selection_stable(self):
        self.run_generation(FakeBackend())
        with self.assertRaises(ValueError):
            self.run_generation(FakeBackend(), config=replace(self.config, strength=.8))
        coords = select_expansions(4, .25, 8, 'root')
        self.assertEqual(len(coords), 4)
        self.assertEqual(coords, select_expansions(4, .25, 8, 'root'))
        self.assertEqual(select_expansions(4, 0, 8, 'root'), [])
    def test_adapter_change_rejects_stale_resume(self):
        self.run_generation(FakeBackend())
        self.adapter.write_bytes(b'different-trained-weights')
        with self.assertRaises(ValueError):
            self.run_generation(FakeBackend())

    def test_child_grid_changes_only_descendant_tile_count_and_bounds(self):
        config = replace(self.config, grid=4, child_grid=2, expansion_fraction=.0625)
        backend = FakeBackend()
        manifest = self.run_generation(backend, 'different-grids', config)
        root = manifest['nodes']['root']
        child = next(node for node in manifest['nodes'].values() if node['parent_id'])
        self.assertEqual((root['grid'], root['width'], root['height']), (4, 256, 256))
        self.assertEqual((child['grid'], child['width'], child['height']), (2, 128, 128))
        self.assertEqual((len(root['tiles']), len(child['tiles'])), (16, 4))
        self.assertEqual(backend.tiles, 20)
        parent_tile = next(tile for tile in root['tiles'] if tile['child_id'])
        self.assertEqual(child['anchor_sha256'], parent_tile['latent_sha256'])
