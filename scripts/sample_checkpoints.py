"""Sample fixed text/seed panels from our adapters using only the approved SD2 base.

Run checkpoints sequentially after training releases the GPU. These are actual
new diffusion samples, never training-image previews or reference-image edits.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from pokemon_mosaic.core import MosaicConfig, atomic_json, file_sha256
from pokemon_mosaic.diffusion import DiffusionBackend, tensor_sha256
from pokemon_mosaic.export import atomic_image

LEGACY_NEGATIVE_PROMPT = 'text, watermark, signature, cropped, malformed, blurry'


def load_panel(path):
    panel=json.loads(Path(path).read_text())
    samples=panel.get('samples')
    if not isinstance(samples,list) or not samples:
        raise ValueError('Panel must contain a nonempty samples list')
    seen=set()
    for sample in samples:
        name=sample.get('id')
        if not isinstance(name,str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}',name) or name in seen:
            raise ValueError('Panel sample IDs must be unique, safe filenames')
        if not isinstance(sample.get('prompt'),str) or not sample['prompt'].strip():
            raise ValueError('Panel samples require a nonempty prompt')
        if not isinstance(sample.get('seed'),int) or not 0 <= sample['seed'] < 2**63:
            raise ValueError('Panel seeds must be integers in [0, 2**63)')
        seen.add(name)
    if 'negative_prompt' in panel and not isinstance(panel['negative_prompt'],str):
        raise ValueError('Panel negative_prompt must be a string')
    return panel


def sample_panel(adapter,panel_path,output,*,steps=30,tile_size=512,guidance=7.5,
                 negative_prompt=None,backend=None):
    adapter=Path(adapter).resolve()
    if adapter.is_dir():
        adapter=adapter/'pytorch_lora_weights.safetensors'
    panel_path=Path(panel_path)
    panel=load_panel(panel_path)
    negative=(negative_prompt if negative_prompt is not None else panel.get('negative_prompt',LEGACY_NEGATIVE_PROMPT))
    config=MosaicConfig(method='bootstrap',grid=1,steps=steps,tile_size=tile_size,guidance=guidance,
                        max_nodes=1,expansion_fraction=0)
    config.validate()
    recipe={'schema_version':1,'config':asdict(config),'adapter_sha256':file_sha256(adapter),
            'panel_sha256':file_sha256(panel_path),'samples':panel['samples'],'negative_prompt':negative,
            'sampling_recipe_version':1}
    fingerprint=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    output=Path(output)
    manifest_path=output/'panel.json'
    previous={}
    record={'schema_version':1,'complete':False,'recipe_hash':fingerprint,'recipe':recipe,'samples':[],
            'interpretation':'Fixed text/seed diffusion samples; no independent-image validation score is claimed.'}
    if manifest_path.is_file():
        old=json.loads(manifest_path.read_text())
        if old.get('recipe_hash') != fingerprint or old.get('recipe') != recipe:
            raise ValueError('Panel output has a different adapter/prompt/seed/sampling recipe; choose a new directory')
        previous={sample['id']:sample for sample in old.get('samples',[])}
        record['metrics']=old.get('metrics',{})
    started=time.monotonic()
    for sample in panel['samples']:
        cached=previous.get(sample['id'])
        if cached:
            asset=output/f"{sample['id']}.png"
            if cached.get('image') == asset.name and asset.is_file() and file_sha256(asset) == cached.get('image_sha256'):
                record['samples'].append(cached)
                continue
        if backend is None:
            backend=DiffusionBackend(config,adapter,negative_prompt=negative)
        sample_started=time.monotonic()
        latent=backend.sample_target(sample['prompt'],sample['seed'])
        image=backend.decode(latent)
        if image.size != (tile_size,tile_size):
            raise ValueError('Checkpoint backend decoded an unexpected sample size')
        image_path=output/f"{sample['id']}.png"
        digest=atomic_image(image_path,image)
        entry={**sample,'image':image_path.name,'image_sha256':digest,
               'latent_sha256':tensor_sha256(latent),'width':image.width,'height':image.height,
               'elapsed_seconds':time.monotonic()-sample_started}
        record['samples'].append(entry)
        atomic_json(manifest_path,record)
        print(json.dumps({'sample':sample['id'],'output':str(image_path),'image_sha256':digest}),flush=True)
    if backend is not None and hasattr(backend,'metrics'):
        record['metrics']=backend.metrics()
    record.update(complete=True,elapsed_seconds=time.monotonic()-started)
    atomic_json(manifest_path,record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter',type=Path,required=True)
    parser.add_argument('--panel',type=Path,required=True,help='JSON {samples:[{id,prompt,seed}],negative_prompt?:str}')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--tile-size',type=int,default=512)
    parser.add_argument('--guidance',type=float,default=7.5)
    parser.add_argument('--negative-prompt')
    args=parser.parse_args()
    record=sample_panel(args.adapter,args.panel,args.output,steps=args.steps,tile_size=args.tile_size,
                        guidance=args.guidance,negative_prompt=args.negative_prompt)
    print(json.dumps({'complete':True,'samples':len(record['samples']),'recipe_hash':record['recipe_hash'],
                      'output':str(args.output/'panel.json')}),flush=True)


if __name__=='__main__':
    main()
