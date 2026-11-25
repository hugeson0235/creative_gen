import json
import tempfile
import unittest
from pathlib import Path
from pokemon_mosaic.core import MosaicConfig, file_sha256
from pokemon_mosaic.generate import generation_recipe, generate_mosaic
from tests.test_generation import CATALOG, FakeBackend


class PromptProfileTests(unittest.TestCase):
    def test_conditioning_changes_when_negative_prompt_changes(self):
        import torch
        from types import SimpleNamespace
        from pokemon_mosaic.diffusion import DiffusionBackend
        def encode(prompt, device, count, classifier_free, *, negative_prompt):
            return torch.tensor([[10.]]), torch.tensor([[float(len(negative_prompt))]])
        backend=DiffusionBackend.__new__(DiffusionBackend)
        backend.device=torch.device('cpu')
        backend.pipe=SimpleNamespace(text_encoder=torch.nn.Identity(),encode_prompt=encode)
        backend.prompt_cache={}
        backend.negative_prompt='text'
        first=backend._condition('a Pokemon')
        backend.negative_prompt='text, scenery'
        second=backend._condition('a Pokemon')
        self.assertFalse(torch.equal(first,second),'negative conditioning must follow the current prompt')
        self.assertEqual(second[0].item(),13.)
        backend.negative_prompt='text'
        self.assertTrue(torch.equal(first,backend._condition('a Pokemon')))

    def test_legacy_identity_unchanged_but_explicit_prompts_are_hashed(self):
        from pokemon_mosaic.prompts import resolve_prompts
        config=MosaicConfig(grid=2,tile_size=64,steps=4,max_nodes=1)
        old,old_hash=generation_recipe(config,'charizard',CATALOG,'adapter')
        self.assertNotIn('prompts',old)
        plan=resolve_prompts('pokemon-v2',['charizard','charmeleon','charmander'])
        new,new_hash=generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan=plan)
        self.assertNotEqual(old_hash,new_hash)
        self.assertEqual(new['prompts'],plan)
        released,released_hash=generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan=plan,release_sha256='a'*64)
        self.assertNotEqual(new_hash,released_hash)
        self.assertEqual(released['release_sha256'],'a'*64)
        changed=json.loads(json.dumps(plan));changed['negative_prompt']+=' clouds'
        self.assertNotEqual(new_hash,generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan=changed)[1])
        changed=json.loads(json.dumps(plan));changed['species']['charmeleon']+=' other color'
        self.assertNotEqual(new_hash,generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan=changed)[1])
    def test_profile_controls_real_target_and_tile_prompts_and_target_cache(self):
        from pokemon_mosaic.prompts import resolve_prompts
        class Capturing(FakeBackend):
            def __init__(self):super().__init__();self.prompts=[]
            def sample_target(self,prompt,seed):self.prompts.append(prompt);return super().sample_target(prompt,seed)
            def sample_tile(self,anchor,prompt,seed,config,**kwargs):self.prompts.append(prompt);return super().sample_tile(anchor,prompt,seed,config,**kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);adapter=root/'weights.safetensors';adapter.write_bytes(b'trained')
            config=MosaicConfig(grid=2,tile_size=64,steps=4,max_nodes=1)
            plan=resolve_prompts('pokemon-v2',['charizard','charmeleon','charmander'])
            first=Capturing()
            result=generate_mosaic(config,'charizard',CATALOG,adapter,root/'first',backend=first,pyramids=False,prompt_plan=plan)
            self.assertEqual(first.prompts[0],plan['species']['charizard'])
            self.assertTrue(all(p==plan['species']['charmeleon'] for p in first.prompts[1:]))
            self.assertEqual(result['prompts'],plan)
            self.assertEqual(result['target_recipe']['negative_prompt'],plan['negative_prompt'])
            changed=json.loads(json.dumps(plan));changed['negative_prompt']+=' noisy'
            second=Capturing()
            generate_mosaic(config,'charizard',CATALOG,adapter,root/'second',backend=second,pyramids=False,prompt_plan=changed)
            self.assertEqual(second.targets,1,'negative prompt must invalidate cached target')
    def test_palette_keeps_canonical_subject_features_and_plain_background(self):
        from pokemon_mosaic.prompts import resolve_prompts
        plan=resolve_prompts('pokemon-v2',['venusaur','ivysaur','bulbasaur'])
        self.assertIn('open',plan['species']['venusaur'])
        self.assertIn('closed',plan['species']['ivysaur'])
        self.assertIn('plain solid',plan['species']['venusaur'])
        with self.assertRaises(ValueError):resolve_prompts('unknown',['charizard'])
