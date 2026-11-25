import copy
import unittest
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image

from pokemon_mosaic.contextual import FAMILIES_V3, FEATURES_V3, contextual_plan, resolve_tile_context
from pokemon_mosaic.prompts import validate_prompt_plan
from pokemon_mosaic.diffusion import protected_guidance_loss
from pokemon_mosaic.core import MosaicConfig
from pokemon_mosaic.generate import generate_mosaic
from scripts.verify_gallery import verify_run
from tests.test_generation import CATALOG, FakeBackend


class ContextualTests(unittest.TestCase):
    def test_twelve_complete_lines_and_literal_prompts(self):
        self.assertEqual(len(FAMILIES_V3), 12)
        self.assertEqual(len(FEATURES_V3), 36)
        for members in FAMILIES_V3.values():
            path = list(reversed(members))
            plan = contextual_plan(path)
            self.assertEqual(validate_prompt_plan(plan, path), plan)
            self.assertNotIn('solid', plan['species'][path[0]])
            self.assertNotIn('scenery', plan['negative_prompt'])

    def test_actual_crop_and_location_determine_recorded_context(self):
        plan = contextual_plan(['charizard', 'charmeleon', 'charmander'])
        red, blue = Image.new('RGB', (512,512), '#b24e34'), Image.new('RGB',(512,512),'#3676b8')
        args = (plan, 'charmeleon', 123, 'root', 0, 0)
        first = resolve_tile_context(*args, red)
        self.assertEqual(first, resolve_tile_context(*args, red))
        self.assertNotEqual(first['prompt'], resolve_tile_context(*args, blue)['prompt'])
        self.assertEqual(first['controls'], {'foreground_protection': .9})
        self.assertIn('charmeleon', first['prompt'])
        with self.assertRaises(ValueError):
            resolve_tile_context(*args, None)

    def test_invalid_optional_controls_rejected(self):
        plan = contextual_plan(['gengar','haunter','gastly'])
        changed = copy.deepcopy(plan)
        changed['tile_context'] = None
        with self.assertRaises(ValueError):
            validate_prompt_plan(changed,list(plan['species']))
        for value in [float('nan'), -1, 2, True]:
            changed = copy.deepcopy(plan)
            changed['tile_context']['foreground_protection'] = value
            with self.assertRaises(ValueError):
                validate_prompt_plan(changed, list(plan['species']))

    def test_gradient_is_reduced_at_subject_center(self):
        image = torch.zeros(1,3,64,64, requires_grad=True)
        target = torch.ones_like(image)
        protected_guidance_loss(image, target, .9).backward()
        protected = image.grad.detach().clone()
        image.grad = None
        protected_guidance_loss(image, target, 0).backward()
        ratio = protected.abs() / image.grad.abs().clamp_min(1e-10)
        self.assertLess(float(ratio[:,:,28:36,28:36].mean()), .2)
        self.assertGreater(float(ratio[:,:,:5,:5].mean()), .8)

    def test_generation_resume_and_verifier_share_actual_prompts_and_controls(self):
        class ContextBackend(FakeBackend):
            def __init__(self):
                super().__init__()
                self.controls = []
            def sample_tile(self, anchor, prompt, seed, config, *, foreground_protection, target_image=None):
                self.controls.append(foreground_protection)
                return super().sample_tile(anchor,prompt,seed,config,target_image=target_image)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter = root/'adapter.safetensors'
            adapter.write_bytes(b'own-test-weights')
            plan = contextual_plan(['charizard','charmeleon','charmander'])
            config = MosaicConfig(grid=2,child_grid=1,tile_size=64,steps=4,max_nodes=2,expansion_fraction=.25)
            for method in ['bootstrap','guided']:
                current = replace(config,method=method)
                output = root/'charizard'/method
                backend = ContextBackend()
                manifest = generate_mosaic(current,'charizard',CATALOG,adapter,output,
                    backend=backend,pyramids=False,prompt_plan=plan)
                self.assertEqual(backend.controls,[.9]*5)
                verify_run(output,'charizard',method,CATALOG,adapter,current,pyramids=False,prompt_plan=plan)
                backend = ContextBackend()
                generate_mosaic(current,'charizard',CATALOG,adapter,output,
                    backend=backend,pyramids=False,prompt_plan=plan)
                self.assertEqual(backend.tiles,0)
                tile = manifest['nodes']['root']['tiles'][0]
                sidecar = output/Path(tile['image']).with_suffix('.json')
                stored = json.loads(sidecar.read_text())
                stored['identity']['controls']['foreground_protection'] = .1
                sidecar.write_text(json.dumps(stored))
                generate_mosaic(current,'charizard',CATALOG,adapter,output,
                    backend=backend,pyramids=False,prompt_plan=plan)
                self.assertEqual(backend.tiles,1)
                changed = copy.deepcopy(plan)
                changed['tile_context']['foreground_protection'] = .5
                with self.assertRaisesRegex(ValueError,'different configuration'):
                    generate_mosaic(current,'charizard',CATALOG,adapter,output,
                        backend=backend,pyramids=False,prompt_plan=changed)


if __name__ == '__main__':
    unittest.main()
