import json
import tempfile
import unittest
from pathlib import Path
from tests.test_generation import FakeBackend


class CheckpointPanelTests(unittest.TestCase):
    def test_panel_validation_and_hashed_actual_samples(self):
        from scripts.sample_checkpoints import sample_panel
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            adapter=root/'adapter.safetensors'
            adapter.write_bytes(b'own-adapter')
            panel=root/'prompts.json'
            panel.write_text(json.dumps({'negative_prompt':'cropped, text','samples':[
                {'id':'charizard-42','prompt':'Charizard on a plain blue background','seed':42},
                {'id':'charmeleon-43','prompt':'Charmeleon on a plain blue background','seed':43}]}))
            backend=FakeBackend()
            record=sample_panel(adapter,panel,root/'samples',tile_size=64,backend=backend)
            self.assertTrue(record['complete'])
            self.assertEqual(len(record['samples']),2)
            self.assertEqual(backend.targets,2)
            self.assertEqual(record['recipe']['negative_prompt'],'cropped, text')
            self.assertTrue(all((root/'samples'/sample['image']).is_file() for sample in record['samples']))
            resumed=FakeBackend()
            self.assertEqual(sample_panel(adapter,panel,root/'samples',tile_size=64,backend=resumed)['recipe_hash'],record['recipe_hash'])
            self.assertEqual(resumed.targets,0)
            adapter.write_bytes(b'changed-own-adapter')
            with self.assertRaises(ValueError):
                sample_panel(adapter,panel,root/'samples',tile_size=64,backend=FakeBackend())
    def test_panel_rejects_unsafe_ids_and_duplicate_samples(self):
        from scripts.sample_checkpoints import load_panel
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'panel.json'
            for samples in [[{'id':'../escape','prompt':'Charizard','seed':1}],
                            [{'id':'same','prompt':'A','seed':1},{'id':'same','prompt':'B','seed':2}]]:
                path.write_text(json.dumps({'samples':samples}))
                with self.assertRaises(ValueError):
                    load_panel(path)
