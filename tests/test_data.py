import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pokemon_mosaic.data import normalize_species, prepare_dataset, prepare_records


def png_bytes(color="red"):
    from PIL import Image
    stream = io.BytesIO()
    Image.new("RGBA", (24, 16), color).save(stream, format="PNG")
    return stream.getvalue()


class DatasetTests(unittest.TestCase):
    def test_label_normalization_preserves_meaning_and_rejects_paths(self):
        self.assertEqual(normalize_species(" Mr. Mime "), "mr-mime")
        self.assertEqual(normalize_species("Nidoran♀"), "nidoran-f")
        self.assertEqual(normalize_species("Farfetch’d"), "farfetchd")
        self.assertEqual(normalize_species("shaymin land"), "shaymin-land")
        for value in ("../pikachu", "", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                normalize_species(value)

    def test_exports_hash_original_bytes_and_filter_requested_species(self):
        from PIL import Image
        raw = png_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            report = prepare_records(
                [{"image": {"bytes": raw}, "text": "Charmander"},
                 {"image": {"bytes": png_bytes("blue")}, "text": "squirtle"}],
                output, species=["charmander"], provenance={"declared_license": "cc0-1.0"},
            )
            records = [json.loads(line) for line in (output / "metadata.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["species"], "charmander")
            self.assertIn("Charmander", records[0]["text"])
            self.assertEqual(records[0]["source_sha256"], hashlib.sha256(raw).hexdigest())
            with Image.open(output / records[0]["file_name"]) as image:
                self.assertEqual(image.mode, "RGB")
            self.assertEqual(report["counts"], {"charmander": 1})
            self.assertEqual(json.loads((output / "provenance.json").read_text())["declared_license"], "cc0-1.0")

    def test_corrupt_and_oversized_images_do_not_export_training_manifest(self):
        for payload, max_pixels in ((b"not an image", 1000), (png_bytes(), 10)):
            with self.subTest(max_pixels=max_pixels), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                with self.assertRaises(ValueError):
                    prepare_records([{"image": {"bytes": payload}, "text": "pikachu"}], output, max_pixels=max_pixels)
                self.assertFalse((output / "metadata.jsonl").exists())

    def test_missing_species_and_duplicate_rows_cannot_silently_reduce_training_set(self):
        row = {"image": {"bytes": png_bytes()}, "text": "pikachu"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "missing"):
                prepare_records([row], Path(tmp), species=["charizard"])
        with tempfile.TemporaryDirectory() as tmp:
            report = prepare_records([row, row], Path(tmp))
            self.assertEqual(report["image_count"], 1)
            self.assertEqual(report["duplicates_removed"], 1)

    def test_local_class_directory_supports_per_image_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "Bulbasaur").mkdir(parents=True)
            (source / "Bulbasaur" / "one.png").write_bytes(png_bytes())
            (source / "metadata.jsonl").write_text(json.dumps({
                "file_name": "Bulbasaur/one.png", "species": "bulbasaur", "creator": "Test artist",
                "license": "CC-BY-4.0", "source_url": "https://example.com/one",
            }) + "\n")
            output = root / "prepared"
            report = prepare_dataset(output, source_dir=source)
            self.assertEqual(report["counts"], {"bulbasaur": 1})
            record = json.loads((output / "metadata.jsonl").read_text())
            self.assertEqual(record["source_provenance"]["creator"], "Test artist")
            self.assertEqual(record["source_provenance"]["license"], "CC-BY-4.0")


if __name__ == "__main__":
    unittest.main()
