"""CPU-only checks for provenance archives and comparison-source identity."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.package_research import SOURCE_FILES, _verified_gallery_files, collect_files, create_bundle
from scripts.plot_gallery import render_comparison


def research_fixture(root):
    for name in SOURCE_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture\n")
    hashes = {
        "adapter_sha256": "models/pokemon-starters/pytorch_lora_weights.safetensors",
        "dataset_metadata_sha256": "data/pokemon/metadata.jsonl",
        "dataset_provenance_sha256": "data/pokemon/provenance.json",
    }
    training = {"status": "complete", "completed_steps": 600,
                **{key: hashlib.sha256((root / path).read_bytes()).hexdigest() for key, path in hashes.items()}}
    (root / "models/pokemon-starters/training.json").write_text(json.dumps(training))


def gallery_fixture(root, adapter_sha256="adapter"):
    from PIL import Image
    recipes = []
    for species in ("charizard", "venusaur", "blastoise"):
        for method in ("bootstrap", "guided"):
            base = root / "artifacts/gallery-v1" / species / method
            base.mkdir(parents=True)
            Image.new("RGB", (32, 32), "blue").save(base / "target.png")
            Image.new("RGB", (64, 64), "green").save(base / "preview.webp")
            config = {"guidance_weight": .5, "guidance_steps": 5}
            identity = species + method
            manifest = {"complete": True, "root_id": "root", "adapter_sha256": adapter_sha256,
                        "run_hash": identity, "config": config, "nodes": {"root": {
                            "anchor_sha256": species, "target": "target.png", "preview": "preview.webp",
                            "asset_sha256": {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
                                             for name in ("target.png", "preview.webp")}}}}
            (base / "manifest.json").write_text(json.dumps(manifest))
            (base / "run.json").write_text(json.dumps({"generation_version": 2 if method == "guided" else 1,
                                                       "config": config, "run_hash": identity}))
            recipes.append({"species": species, "method": method, "run_hash": identity,
                            "manifest_sha256": hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest(),
                            "run_json_sha256": hashlib.sha256((base / "run.json").read_bytes()).hexdigest()})
    report = root / "runs/gallery-v1/verification.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"passed": True, "total_tiles": 576, "recipes": recipes}))


class ResearchToolTests(unittest.TestCase):
    def test_archive_preserves_payload_hashes_without_training_images_or_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            research_fixture(root)
            for relative in ("data/pokemon/images/source.png", "models/pokemon-starters/checkpoint-00600/state.pt",
                             "web/.openai/hosting.json", ".env", "data/pokemon/source/train.parquet"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"must not archive")
            first, second = root / "first.zip", root / "second.zip"
            create_bundle(root, first, require_complete=False)
            create_bundle(root, second, require_complete=False)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                names = set(archive.namelist())
                self.assertIn("models/pokemon-starters/pytorch_lora_weights.safetensors", names)
                self.assertIn("data/pokemon/provenance.json", names)
                self.assertFalse(any("/images/" in name or "checkpoint-" in name or ".openai" in name
                                     or name.endswith(".parquet") or name == ".env" for name in names))
                report = json.loads(archive.read("BUNDLE_MANIFEST.json"))
                self.assertFalse(report["final_gallery_verified"])
                for name, detail in report["files"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), detail["sha256"])

    def test_bundle_refuses_source_symlink_outside_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "project"
            root.mkdir()
            outside = base / "outside.txt"
            outside.write_text("not project data")
            (root / "README.md").symlink_to(outside)
            with self.assertRaises(ValueError):
                collect_files(root, require_complete=False)

    def test_changed_run_file_invalidates_successful_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gallery_fixture(root)
            self.assertTrue(_verified_gallery_files(root, "adapter")[1])
            path = root / "artifacts/gallery-v1/charizard/guided/run.json"
            run = json.loads(path.read_text())
            run["unverified_change"] = True
            path.write_text(json.dumps(run))
            self.assertFalse(_verified_gallery_files(root, "adapter")[1])

    def test_comparison_refuses_methods_with_different_decoded_targets(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gallery_fixture(root)
            base = root / "artifacts/gallery-v1/charizard/guided"
            Image.new("RGB", (32, 32), "red").save(base / "target.png")
            manifest = json.loads((base / "manifest.json").read_text())
            manifest["nodes"]["root"]["asset_sha256"]["target.png"] = hashlib.sha256((base / "target.png").read_bytes()).hexdigest()
            (base / "manifest.json").write_text(json.dumps(manifest))
            output = root / "comparison.jpg"
            with self.assertRaises(ValueError):
                render_comparison(root, output)
            self.assertFalse(output.exists())

    def test_fresh_verification_cannot_certify_an_older_comparison_figure(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            research_fixture(root)
            adapter_hash = hashlib.sha256((root / "models/pokemon-starters/pytorch_lora_weights.safetensors").read_bytes()).hexdigest()
            gallery_fixture(root, adapter_hash)
            figure = root / "docs/figures/gallery-comparison.jpg"
            render_comparison(root, figure, panel_size=128)
            files, ready = collect_files(root)
            self.assertTrue(ready)
            self.assertIn(Path("docs/figures/gallery-comparison.json"), files)
            provenance = json.loads(figure.with_suffix(".json").read_text())
            self.assertEqual(len(provenance["sources"]), 6)
            original_figure = figure.read_bytes()
            figure.write_bytes(original_figure + b"tampered")
            with self.assertRaisesRegex(ValueError, "[Cc]omparison"):
                collect_files(root)
            figure.write_bytes(original_figure)
            base = root / "artifacts/gallery-v1/charizard/guided"
            Image.new("RGB", (64, 64), "red").save(base / "preview.webp")
            manifest = json.loads((base / "manifest.json").read_text())
            manifest["nodes"]["root"]["asset_sha256"]["preview.webp"] = hashlib.sha256((base / "preview.webp").read_bytes()).hexdigest()
            (base / "manifest.json").write_text(json.dumps(manifest))
            report_path = root / "runs/gallery-v1/verification.json"
            report = json.loads(report_path.read_text())
            for row in report["recipes"]:
                if (row["species"], row["method"]) == ("charizard", "guided"):
                    row["manifest_sha256"] = hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest()
            report_path.write_text(json.dumps(report))
            self.assertTrue(_verified_gallery_files(root, adapter_hash)[1])
            with self.assertRaisesRegex(ValueError, "[Cc]omparison"):
                collect_files(root)


if __name__ == "__main__":
    unittest.main()
