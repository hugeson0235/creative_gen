import json
import tempfile
import unittest
from pathlib import Path

from pokemon_mosaic.gallery import stage_gallery


class GalleryTests(unittest.TestCase):
    def fixture(self, root):
        run = root / "run"
        run.mkdir()
        (run / "preview.webp").write_bytes(b"generated-image")
        (run / "weights.pt").write_bytes(b"private-latent")
        (run / "training.png").write_bytes(b"training-image")
        manifest = {"schema_version": 1, "complete": True, "root_id": "root", "species": "charizard", "method": "bootstrap", "nodes": {"root": {"id": "root", "species": "charizard", "preview": "preview.webp", "target": "preview.webp", "mosaic": "preview.webp", "anchor": "weights.pt", "grid": 1, "tiles": [], "pyramid": None}}}
        (run / "manifest.json").write_text(json.dumps(manifest))
        return run

    def test_stages_only_referenced_visual_assets(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = self.fixture(root)
            result = stage_gallery({"schema_version": 1, "species": [{"name": "charizard"}]}, [run], root / "site")
            self.assertEqual(len(result["gallery"]), 1)
            self.assertTrue((root / "site/gallery/charizard/bootstrap/preview.webp").exists())
            self.assertFalse(list((root / "site").rglob("*.pt")))
            self.assertFalse(list((root / "site").rglob("training.png")))
            public = json.loads((root / "site/gallery/charizard/bootstrap/manifest.json").read_text())
            self.assertNotIn("anchor", public["nodes"]["root"])

    def test_rejects_missing_asset_before_staging(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = self.fixture(root)
            (run / "preview.webp").unlink()
            with self.assertRaises(ValueError):
                stage_gallery({"species": []}, [run], root / "site")

    def test_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run = self.fixture(root)
            path = run / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["nodes"]["root"]["target"] = "../secret.png"
            path.write_text(json.dumps(manifest))
            (root / "secret.png").write_bytes(b"private")
            with self.assertRaises(ValueError):
                stage_gallery({"species": []}, [run], root / "site")
