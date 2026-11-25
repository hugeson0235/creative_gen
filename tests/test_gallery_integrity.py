"""Acceptance regressions for recipe-safe and image-free-bundle regeneration."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pokemon_mosaic.core import MosaicConfig
from pokemon_mosaic.generate import generate_mosaic
from tests.test_generation import CATALOG, FakeBackend


class GalleryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter = self.root/'adapter.safetensors'
        self.adapter.write_bytes(b'trained-test-adapter')
        self.directory = self.root/'charizard'/'bootstrap'
        self.config = MosaicConfig(grid=2, tile_size=64, steps=4, max_nodes=1, expansion_fraction=0)
        self.manifest = generate_mosaic(self.config, 'charizard', CATALOG, self.adapter,
                                       self.directory, backend=FakeBackend(), pyramids=True)
    def tearDown(self):
        self.temp.cleanup()
    def completed(self, catalog=CATALOG):
        from scripts.generate_gallery import completed_output
        return completed_output(self.directory, 'charizard', 'bootstrap', catalog,
                                self.adapter, self.config, pyramids=True)
    def verify(self, catalog=CATALOG):
        from scripts.verify_gallery import verify_run
        return verify_run(self.directory, 'charizard', 'bootstrap', catalog,
                          self.adapter, self.config, pyramids=True)
    def test_complete_assets_skip_but_image_free_bundle_regenerates(self):
        self.assertIsNotNone(self.completed())
        image = self.directory/self.manifest['nodes']['root']['preview']
        image.unlink()
        self.assertIsNone(self.completed())
        with self.assertRaises((ValueError, OSError)):
            self.verify()
    def test_missing_latent_or_corrupt_visual_does_not_skip(self):
        node = self.manifest['nodes']['root']
        (self.directory/node['tiles'][0]['latent']).unlink()
        self.assertIsNone(self.completed())
        generate_mosaic(self.config, 'charizard', CATALOG, self.adapter,
                        self.directory, backend=FakeBackend(), pyramids=True)
        (self.directory/node['mosaic']).write_bytes(b'corrupt-node-visual')
        self.assertIsNone(self.completed())
        with self.assertRaisesRegex(ValueError, 'hash|visual'):
            self.verify()
    def test_copied_species_manifest_rejected(self):
        path = self.directory/'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['species'] = 'blastoise'
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'recipe|species|identity'):
            self.completed()
        with self.assertRaises(ValueError):
            self.verify()
    def test_current_catalog_ancestry_must_match(self):
        catalog = json.loads(json.dumps(CATALOG))
        catalog['species'][0]['predecessor'] = 'charmander'
        with self.assertRaisesRegex(ValueError, 'recipe|identity'):
            self.completed(catalog)
        with self.assertRaises(ValueError):
            self.verify(catalog)
    def test_run_recipe_fields_checked_even_when_hash_was_copied(self):
        path = self.directory/'run.json'
        run = json.loads(path.read_text())
        run['species'] = 'venusaur'
        path.write_text(json.dumps(run))
        with self.assertRaises(ValueError):
            self.completed()
    def test_directory_identity_is_checked(self):
        from scripts.verify_gallery import verify_run
        with self.assertRaisesRegex(ValueError, 'directory'):
            verify_run(self.directory, 'charmeleon', 'bootstrap', CATALOG,
                       self.adapter, self.config)

    def test_corrupt_anchor_checkpoint_requests_regeneration(self):
        anchor = self.directory/self.manifest['nodes']['root']['anchor']
        anchor.write_bytes(b'corrupt-latent-checkpoint')
        self.assertIsNone(self.completed())
        with self.assertRaisesRegex(ValueError, 'checkpoint|latent'):
            self.verify()
