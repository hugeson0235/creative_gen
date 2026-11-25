"""Bounded paired native512 pilot on actual 16x16 generated target crops."""
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from pokemon_mosaic.contextual import contextual_plan, FAMILIES_V3, NEGATIVE_V3, resolve_tile_context
from pokemon_mosaic.core import MosaicConfig, atomic_json, file_sha256, stable_seed
from pokemon_mosaic.diffusion import DiffusionBackend, tensor_sha256
from pokemon_mosaic.export import atomic_image
from pokemon_mosaic.generate import _cached_target
from pokemon_mosaic.prompts import validate_prompt_plan

COORDINATES = [(6,8),(10,8),(13,0),(0,15)]


def pilot(adapter,output,species,strengths=(.85,.95),*,prompt_plans=None):
    if not species or len(species)!=len(set(species)) or any(root not in FAMILIES_V3 for root in species):
        raise ValueError('Pilot requires unique supported root species')
    if prompt_plans is not None:
        if not isinstance(prompt_plans,dict) or not set(species)<=prompt_plans.keys():
            raise ValueError('prompt_plans must map every requested root to its literal contextual plan')
        validated = {}
        for root,plan in prompt_plans.items():
            if root not in FAMILIES_V3:
                raise ValueError('Unknown root in pilot prompt_plans')
            plan = validate_prompt_plan(plan,list(reversed(FAMILIES_V3[root])))
            if 'tile_context' not in plan or plan['negative_prompt']!=NEGATIVE_V3:
                raise ValueError('Pilot requires contextual rules and the expected literal negative prompt')
            validated[root] = plan
        prompt_plans = validated
    adapter=Path(adapter)
    if adapter.is_dir():adapter=adapter/'pytorch_lora_weights.safetensors'
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    digest=file_sha256(adapter)
    recipe={'adapter_sha256':digest,'species':species,'grid':16,'coordinates':COORDINATES,
        'seed':42,'steps':30,'guidance':7.5,'strengths':list(strengths),
        'weights':[.15,.5],'foreground_protection':.9,'version':1}
    if prompt_plans is not None:
        recipe['prompt_plans'] = prompt_plans
    identity=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    record_path=output/'pilot.json'
    previous={}
    if record_path.exists():
        old=json.loads(record_path.read_text())
        if old.get('identity')!=identity:raise ValueError('Different pilot output identity')
        previous={r['id']:r for r in old['tiles']}
    record={'identity':identity,'recipe':recipe,'complete':False,'tiles':[],'targets':{}}
    config=MosaicConfig(grid=16,child_grid=8,tile_size=512,steps=30,seed=42,strength=.95,method='guided')
    backend=DiffusionBackend(config,adapter,negative_prompt=contextual_plan(['charizard'])['negative_prompt'])
    started=time.monotonic()
    for root in species:
        plan=(prompt_plans[root] if prompt_plans is not None else contextual_plan(list(reversed(FAMILIES_V3[root]))))
        prompt=plan['species'][root]
        seed=plan.get('target_seed',stable_seed(config.seed,root,'target'))
        target,_=_cached_target(backend,config,prompt,seed,digest,output/'.target-cache',negative_prompt=plan['negative_prompt'])
        image=backend.decode(target);atomic_image(output/f'{root}-target.png',image)
        record['targets'][root]={'latent_sha256':tensor_sha256(target),'image_sha256':file_sha256(output/f'{root}-target.png'),'seed':seed}
        canvas=image.resize((8192,8192),Image.Resampling.LANCZOS)
        expanded=F.interpolate(target.float(),size=(1024,1024),mode='bicubic',align_corners=False)
        predecessor=FAMILIES_V3[root][-2]
        settings=[('bootstrap',strength,0,.9) for strength in strengths]
        settings += [('guided',strength,weight,.9) for strength in strengths for weight in [.15,.5]]
        settings += [('guided',max(strengths),.15,0)]
        sheet=Image.new('RGB',((len(settings)+1)*192,len(COORDINATES)*220+24),'white');draw=ImageDraw.Draw(sheet)
        for ri,(row,col) in enumerate(COORDINATES):
            crop=canvas.crop((col*512,row*512,(col+1)*512,(row+1)*512))
            atomic_image(output/f'{root}-crop-{row}-{col}.png',crop)
            sheet.paste(crop.resize((192,192)),(0,24+ri*220));draw.text((4,ri*220+218),f'crop {row},{col}',fill='black')
            anchor=expanded[:,:,row*64:(row+1)*64,col*64:(col+1)*64].contiguous()
            for si,(method,strength,weight,protection) in enumerate(settings):
                key=f'{root}-{row}-{col}-{method}-{strength}-{weight}-{protection}'
                path=output/f'{key}.png'
                entry=previous.get(key)
                if not entry or not path.exists() or file_sha256(path)!=entry['image_sha256']:
                    actual=replace(config,method=method,strength=strength,guidance_weight=weight)
                    control_plan=deepcopy(plan)
                    control_plan['tile_context']['foreground_protection']=protection
                    context=resolve_tile_context(control_plan,predecessor,config.seed,'root',row,col,crop)
                    tile_seed=stable_seed(config.seed,'root','tile',row,col)
                    tick=time.monotonic()
                    latent=backend.sample_tile(anchor,context['prompt'],tile_seed,actual,
                        target_image=crop if method=='guided' else None,**context['controls'])
                    result=backend.decode(latent);atomic_image(path,result)
                    entry={'id':key,'species':predecessor,'method':method,'strength':strength,
                        'guidance_weight':weight,'controls':context['controls'],'prompt':context['prompt'],
                        'seed':tile_seed,'anchor_sha256':tensor_sha256(anchor),'target_crop_sha256':hashlib.sha256(crop.tobytes()).hexdigest(),
                        'image_sha256':file_sha256(path),'latent_sha256':tensor_sha256(latent),'elapsed_seconds':time.monotonic()-tick}
                record['tiles'].append(entry);atomic_json(record_path,record)
                with Image.open(path) as result:sheet.paste(result.resize((192,192)),((si+1)*192,24+ri*220))
                draw.text(((si+1)*192+2,ri*220+218),f'{method[:1]} s{strength} w{weight} p{protection}',fill='black')
                print(json.dumps({'pilot':key,'elapsed_seconds':entry['elapsed_seconds']}),flush=True)
        sheet.save(output/f'{root}-comparison.jpg',quality=94)
    record.update(complete=True,elapsed_seconds=time.monotonic()-started,metrics=backend.metrics())
    atomic_json(record_path,record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--species',nargs='+',default=['charizard','poliwrath'])
    p.add_argument('--strengths',nargs='+',type=float,default=[.85,.95])
    p.add_argument('--prompt-plans',type=Path,help='JSON mapping of roots to complete literal contextual prompt plans')
    args=p.parse_args()
    plans=json.loads(args.prompt_plans.read_text()) if args.prompt_plans else None
    if args.prompt_plans and not isinstance(plans,dict):
        p.error('--prompt-plans must contain a JSON mapping')
    r=pilot(args.adapter,args.output,args.species,args.strengths,prompt_plans=plans)
    print(json.dumps({'complete':r['complete'],'tiles':len(r['tiles']),'seconds':r['elapsed_seconds']}),flush=True)
