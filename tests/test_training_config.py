import json
import tempfile
import unittest
from pathlib import Path
import hashlib

from pokemon_mosaic.train import TrainingConfig, training_identity, load_training_rows


class TrainingConfigTests(unittest.TestCase):
    def test_rejects_empty_or_invalid_training(self):
        for kwargs in [{"steps": 0}, {"rank": 0}, {"learning_rate": float("nan")}, {"resolution": 513}, {"accumulation": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs).validate()

    def test_data_change_invalidates_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metadata.jsonl"
            p.write_text('{"species":"charizard"}\n')
            first = training_identity(TrainingConfig(), p)
            p.write_text('{"species":"charmeleon"}\n')
            self.assertNotEqual(first, training_identity(TrainingConfig(), p))

    def test_training_rows_reject_escape_and_missing_images(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metadata.jsonl"
            for filename in ["../outside.png", "missing.png"]:
                p.write_text(json.dumps({"file_name": filename, "text": "a Pokemon", "species": "charizard"}) + '\n')
                with self.subTest(filename=filename), self.assertRaises(ValueError):
                    load_training_rows(p)

    def test_empty_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metadata.jsonl"
            p.write_text('')
            with self.assertRaises(ValueError):
                load_training_rows(p)

    def test_modified_prepared_image_is_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metadata.jsonl"
            image = Path(d) / "image.png"
            image.write_bytes(b"original")
            p.write_text(json.dumps({"file_name": "image.png", "text": "Charizard", "species": "charizard", "prepared_sha256": hashlib.sha256(b"original").hexdigest()}) + "\n")
            load_training_rows(p)
            image.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_training_rows(p)

    def test_local_images_without_recorded_hash_affect_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metadata.jsonl"
            image = Path(d) / "image.png"
            image.write_bytes(b"original")
            p.write_text(json.dumps({"file_name": "image.png", "text": "Charizard"}) + "\n")
            first = training_identity(TrainingConfig(), p)
            image.write_bytes(b"changed")
            self.assertNotEqual(first, training_identity(TrainingConfig(), p))

    def test_final_checkpoint_can_export_without_another_update(self):
        from pokemon_mosaic.train import validate_adapter_update
        validate_adapter_update(0.0, completed_before=600, requested_steps=600)
        with self.assertRaises(RuntimeError):
            validate_adapter_update(0.0, completed_before=0, requested_steps=600)
