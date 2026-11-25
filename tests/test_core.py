import tempfile
import unittest
from pathlib import Path

from pokemon_mosaic.core import MosaicConfig, atomic_json, stable_seed, file_sha256


class CoreTests(unittest.TestCase):
    def test_seed_namespaces_are_stable_and_independent(self):
        first = stable_seed(42, "root", "0", "1")
        self.assertEqual(first, stable_seed(42, "root", "0", "1"))
        self.assertNotEqual(first, stable_seed(42, "root/0,1", "0", "1"))
        self.assertNotEqual(stable_seed(1, "ab", "c"), stable_seed(1, "a", "bc"))
        self.assertTrue(0 <= first < 2**63)

    def test_configuration_change_invalidates_fingerprint(self):
        self.assertEqual(MosaicConfig().fingerprint(), MosaicConfig().fingerprint())
        self.assertNotEqual(MosaicConfig().fingerprint(), MosaicConfig(strength=0.8).fingerprint())

    def test_child_grid_is_validated_and_changes_the_recipe(self):
        self.assertNotEqual(MosaicConfig().fingerprint(), MosaicConfig(child_grid=2).fingerprint())
        for size in [0, -1, 1.5, 33]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                MosaicConfig(child_grid=size).validate()

    def test_invalid_generation_is_rejected(self):
        for kwargs in [{"grid": 0}, {"strength": 0}, {"strength": 1.1}, {"expansion_fraction": -1}, {"expansion_fraction": 1.1}, {"max_nodes": 0}, {"tile_size": 513}, {"method": "unknown"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MosaicConfig(**kwargs).validate()

    def test_json_write_and_known_sha(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nested/result.json"
            atomic_json(p, {"name": "Charizard"})
            self.assertIn('"Charizard"', p.read_text())
            self.assertFalse(list(p.parent.glob('*.tmp')))
            p.write_bytes(b"abc")
            self.assertEqual(file_sha256(p), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
