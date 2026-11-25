"""Optional pyramid exports preserve legacy defaults and native tile assets."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pokemon_mosaic.generate import generate_mosaic
from pokemon_mosaic.release import (load_release, generation_command, completed_run,
    verify_release, stage_release, generate_release, canonical_sha256)
from tests.test_generation import FakeBackend
from tests.test_release import fixture


class ReleasePyramidTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.recipe = fixture(self.root)
        self.data = json.loads(self.recipe.read_text())

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        self.recipe.write_text(json.dumps(self.data))

    def load(self):
        return load_release(self.recipe, root=self.root)

    def generate(self, release):
        for name, method in release.pairs():
            generate_mosaic(release.config(method), name, release.catalog, release.path('adapter'),
                release.run_path(name, method), backend=FakeBackend(),
                prompt_plan=release.data['prompts'][name], release_sha256=release.sha256,
                pyramids=release.data.get('pyramids', True))

    def test_absent_flag_retains_legacy_recipe_hash_and_command(self):
        expected = canonical_sha256(self.data)
        release = self.load()
        self.assertEqual(release.sha256, expected)
        self.assertNotIn('pyramids', release.data)
        self.assertNotIn('--no-pyramids', generation_command(release, 'charizard', 'bootstrap'))
        self.generate(release)
        self.assertIsNotNone(completed_run(release, 'charizard', 'bootstrap'))
        self.assertTrue(verify_release(release)['passed'])

    def test_false_flag_flows_through_command_verification_completion_and_staging(self):
        self.data['pyramids'] = False
        self.save()
        release = self.load()
        self.assertIn('--no-pyramids', generation_command(release, 'charizard', 'guided'))
        self.generate(release)
        for name, method in release.pairs():
            manifest = completed_run(release, name, method)
            self.assertIsNotNone(manifest)
            for node in manifest['nodes'].values():
                self.assertIsNone(node['pyramid'])
                self.assertTrue((release.run_path(name, method) / node['mosaic']).is_file())
                self.assertFalse((release.run_path(name, method) / 'nodes' / node['id'] / 'pyramid').exists())
        report = verify_release(release)
        self.assertEqual(report['total_tiles'], 16)
        with patch('pokemon_mosaic.release.subprocess.Popen', side_effect=AssertionError('No GPU expected')):
            self.assertEqual(len(generate_release(release)), 2)
        staged = stage_release(release)
        self.assertEqual(len(staged['gallery']), 2)
        for entry in staged['gallery']:
            public = json.loads((release.path('site_output') / entry['manifest']).read_text())
            self.assertTrue(all(node['pyramid'] is None for node in public['nodes'].values()))

    def test_flag_changes_reject_preexisting_run_reuse(self):
        release = self.load()
        self.generate(release)
        self.data['pyramids'] = False
        self.save()
        with self.assertRaisesRegex(ValueError, 'recipe|identity'):
            completed_run(self.load(), 'charizard', 'bootstrap')

    def test_invalid_nonboolean_pyramid_flags_fail_preflight(self):
        for value in [None, 0, 1, 'false', [], {}]:
            self.data['pyramids'] = value
            self.save()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load()


if __name__ == '__main__':
    unittest.main()
