"""Curated text-only target seeds remain explicit, hashed and method-paired."""
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from pokemon_mosaic.core import MosaicConfig, stable_seed
from pokemon_mosaic.generate import generate_mosaic, generation_recipe
from pokemon_mosaic.prompts import resolve_prompts, validate_prompt_plan
from tests.test_generation import CATALOG, FakeBackend

PATH=['charizard','charmeleon','charmander']

class SeedBackend(FakeBackend):
    def __init__(self):
        super().__init__();self.target_seeds=[]
    def sample_target(self,prompt,seed):
        self.target_seeds.append(seed)
        return super().sample_target(prompt,seed)


class TargetSeedTests(unittest.TestCase):
    def test_explicit_seed_validation_excludes_bools_and_invalid_range(self):
        plan=resolve_prompts('pokemon-v2',PATH)
        for seed in [True,False,None,1.5,'1',-1,2**63]:
            with self.subTest(seed=seed),self.assertRaisesRegex(ValueError,'target_seed'):
                validate_prompt_plan({**plan,'target_seed':seed},PATH)
        for seed in [0,2**63-1]:
            self.assertEqual(validate_prompt_plan({**plan,'target_seed':seed},PATH)['target_seed'],seed)
    def test_absent_override_retains_exact_hash_and_override_changes_it(self):
        config=MosaicConfig(grid=2,tile_size=64,steps=4,max_nodes=1)
        plan=resolve_prompts('pokemon-v2',PATH)
        self.assertNotIn('target_seed',plan)
        expected={'config':asdict(config),'species':'charizard','evolution_path':PATH,
                  'adapter_sha256':'adapter','generation_version':3,'pyramids':True,'prompts':plan}
        expected_hash=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
        recipe,digest=generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan=plan)
        self.assertEqual((recipe,digest),(expected,expected_hash))
        override=generation_recipe(config,'charizard',CATALOG,'adapter',prompt_plan={**plan,'target_seed':0})[1]
        self.assertNotEqual(override,digest)
    def test_actual_seed_cache_pairing_and_verifier_rejects_wrong_seed(self):
        from scripts.verify_gallery import verify_run
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);adapter=root/'weights.safetensors';adapter.write_bytes(b'our-adapter')
            config=MosaicConfig(grid=2,tile_size=64,steps=4,max_nodes=1)
            plan={**resolve_prompts('pokemon-v2',PATH),'target_seed':0}
            output=root/'charizard'/'bootstrap'
            backend=SeedBackend()
            manifest=generate_mosaic(config,'charizard',CATALOG,adapter,output,backend=backend,prompt_plan=plan)
            self.assertEqual(backend.target_seeds,[0])
            self.assertEqual(manifest['target_recipe']['seed'],0)
            second=SeedBackend()
            paired=generate_mosaic(replace(config,method='guided'),'charizard',CATALOG,adapter,
                root/'charizard'/'guided',backend=second,prompt_plan=plan)
            self.assertEqual(second.targets,0)
            self.assertEqual(manifest['nodes']['root']['anchor_sha256'],paired['nodes']['root']['anchor_sha256'])
            changed=SeedBackend()
            generate_mosaic(config,'charizard',CATALOG,adapter,root/'changed',backend=changed,
                target_cache=root/'charizard'/'.target-cache',prompt_plan={**plan,'target_seed':1})
            self.assertEqual(changed.target_seeds,[1])
            verify_run(output,'charizard','bootstrap',CATALOG,adapter,config,prompt_plan=plan)
            for wrong_seed in [1,False]:
                manifest['target_recipe']['seed']=wrong_seed
                (output/'manifest.json').write_text(json.dumps(manifest))
                with self.subTest(seed=wrong_seed),self.assertRaisesRegex(ValueError,'seed'):
                    verify_run(output,'charizard','bootstrap',CATALOG,adapter,config,prompt_plan=plan)
    def test_explicit_plan_without_override_keeps_derived_actual_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);adapter=root/'weights.safetensors';adapter.write_bytes(b'trained')
            config=MosaicConfig(grid=1,tile_size=64,steps=4,max_nodes=1)
            backend=SeedBackend()
            generate_mosaic(config,'charizard',CATALOG,adapter,root/'run',backend=backend,
                prompt_plan=resolve_prompts('pokemon-v2',PATH),pyramids=False)
            self.assertEqual(backend.target_seeds,[stable_seed(config.seed,'charizard','target')])
    def test_release_prewarming_uses_same_curated_seed_as_generator(self):
        from tests.test_release import fixture
        from pokemon_mosaic.release import load_release, _prewarm_targets
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=fixture(root)
            recipe=json.loads(path.read_text());recipe['prompts']['charizard']['target_seed']=77
            path.write_text(json.dumps(recipe));release=load_release(path,root=root)
            warm=SeedBackend()
            with patch('pokemon_mosaic.diffusion.DiffusionBackend',return_value=warm):
                _prewarm_targets(release)
            self.assertEqual(warm.target_seeds,[77])
            actual=SeedBackend()
            generate_mosaic(release.config('bootstrap'),'charizard',release.catalog,release.path('adapter'),
                release.run_path('charizard','bootstrap'),backend=actual,
                target_cache=release.path('output_root')/'.target-cache',
                prompt_plan=release.data['prompts']['charizard'],release_sha256=release.sha256)
            self.assertEqual(actual.targets,0)
