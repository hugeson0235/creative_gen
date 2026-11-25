"""Curated pilot roots retain literal prompts/seeds and legacy defaults."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from pokemon_mosaic.contextual import contextual_plan, resolve_tile_context
from pokemon_mosaic.core import file_sha256, stable_seed
from scripts.pilot_contextual import COORDINATES, pilot


class PilotBackend:
    instances = []
    def __init__(self,config,adapter,*,negative_prompt):
        self.negative_prompt=negative_prompt
        self.targets=[]
        self.tiles=[]
        self.instances.append(self)
    def sample_target(self,prompt,seed):
        self.targets.append((prompt,seed))
        return torch.full((1,4,64,64),(seed%97)/97)
    def sample_tile(self,anchor,prompt,seed,config,*,target_image=None,foreground_protection=0):
        self.tiles.append((prompt,seed,config.method,foreground_protection))
        return anchor*.8+((seed%71)/71)*.2
    def decode(self,latent):
        return Image.new('RGB',(512,512),(int(latent.mean()*100)%255,60,100))
    def metrics(self):
        return {}


class ContextualPilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.root=Path(self.temporary.name)
        self.adapter=self.root/'adapter.safetensors'
        self.adapter.write_bytes(b'own adapter')
        PilotBackend.instances=[]
    def tearDown(self):
        self.temporary.cleanup()
    def require_option(self):
        self.assertIn('prompt_plans',inspect.signature(pilot).parameters)
    def plans(self):
        plan=contextual_plan(['charizard','charmeleon','charmander'])
        plan['species']['charizard']='A literal curated Charizard root in a rocky meadow'
        plan['target_seed']=3034
        plan['tile_batching']={'version':1,'size':2}
        return {'charizard':plan,'venusaur':contextual_plan(['venusaur','ivysaur','bulbasaur'])}

    def test_default_recipe_and_target_behavior_stay_exactly_legacy(self):
        with patch('scripts.pilot_contextual.DiffusionBackend',PilotBackend):
            record=pilot(self.adapter,self.root/'legacy',['charizard'])
        expected={'adapter_sha256':file_sha256(self.adapter),'species':['charizard'],'grid':16,
            'coordinates':COORDINATES,'seed':42,'steps':30,'guidance':7.5,'strengths':[.85,.95],
            'weights':[.15,.5],'foreground_protection':.9,'version':1}
        self.assertEqual(record['recipe'],expected)
        self.assertEqual(record['identity'],hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest())
        factory=contextual_plan(['charizard','charmeleon','charmander'])
        self.assertEqual(PilotBackend.instances[0].targets,[(factory['species']['charizard'],stable_seed(42,'charizard','target'))])
        self.assertEqual(len(record['tiles']),28)

    def test_curated_plan_target_and_controls_are_preserved_and_hash_bound(self):
        self.require_option()
        plans=self.plans();original=copy.deepcopy(plans);captured=[]
        def resolve(plan,*args):
            captured.append(copy.deepcopy(plan))
            return resolve_tile_context(plan,*args)
        with patch('scripts.pilot_contextual.DiffusionBackend',PilotBackend),patch(
            'scripts.pilot_contextual.resolve_tile_context',side_effect=resolve):
            record=pilot(self.adapter,self.root/'curated',['charizard'],strengths=(.95,),prompt_plans=plans)
        self.assertEqual(plans,original)
        self.assertEqual(record['recipe']['prompt_plans'],original)
        self.assertEqual(PilotBackend.instances[0].targets,[(original['charizard']['species']['charizard'],3034)])
        self.assertEqual(record['targets']['charizard']['seed'],3034)
        self.assertEqual({p['tile_context']['foreground_protection'] for p in captured},{0,.9})
        for control in captured:
            control['tile_context']['foreground_protection']=original['charizard']['tile_context']['foreground_protection']
            self.assertEqual(control,original['charizard'])

    def test_invalid_or_unmatched_plans_fail_before_backend_construction(self):
        self.require_option()
        valid=self.plans()
        wrong_path=copy.deepcopy(valid);wrong_path['charizard']['species'].pop('charmander')
        wrong_negative=copy.deepcopy(valid);wrong_negative['charizard']['negative_prompt']='different'
        no_context=copy.deepcopy(valid);no_context['charizard'].pop('tile_context')
        bad_extra=copy.deepcopy(valid);bad_extra['venusaur']['negative_prompt']='different'
        for index,value in enumerate([{},[],{'unknown':valid['charizard']},wrong_path,wrong_negative,no_context,bad_extra]):
            with self.subTest(value=value),patch('scripts.pilot_contextual.DiffusionBackend',side_effect=AssertionError('No GPU/backend')):
                with self.assertRaises(ValueError):
                    pilot(self.adapter,self.root/f'invalid-{index}',['charizard'],prompt_plans=value)

    def test_changed_literal_plan_rejects_old_pilot_resume(self):
        self.require_option()
        plans=self.plans()
        with patch('scripts.pilot_contextual.DiffusionBackend',PilotBackend):
            pilot(self.adapter,self.root/'resume',['charizard'],strengths=(.95,),prompt_plans=plans)
            resumed=pilot(self.adapter,self.root/'resume',['charizard'],strengths=(.95,),prompt_plans=plans)
        self.assertTrue(resumed['complete'])
        self.assertEqual(PilotBackend.instances[-1].targets,[])
        self.assertEqual(PilotBackend.instances[-1].tiles,[])
        for key in ('target_seed','species'):
            changed=copy.deepcopy(plans)
            if key=='target_seed':changed['charizard']['target_seed']+=1
            else:changed['charizard']['species']['charizard']+=' changed'
            with self.subTest(field=key),patch('scripts.pilot_contextual.DiffusionBackend',side_effect=AssertionError('No GPU/backend')):
                with self.assertRaisesRegex(ValueError,'identity'):
                    pilot(self.adapter,self.root/'resume',['charizard'],strengths=(.95,),prompt_plans=changed)

    def test_cli_exposes_literal_prompt_mapping(self):
        result=subprocess.run([sys.executable,'scripts/pilot_contextual.py','--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--prompt-plans',result.stdout)


if __name__=='__main__':
    unittest.main()
