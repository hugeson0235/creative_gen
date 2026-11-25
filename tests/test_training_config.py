import json
import tempfile
import unittest
from pathlib import Path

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
