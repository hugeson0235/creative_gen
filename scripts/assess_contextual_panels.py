"""Hash-check matched generated panels and measure background texture, not identity."""
import argparse
from dataclasses import asdict
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pokemon_mosaic.contextual import FAMILIES_V3
from pokemon_mosaic.core import MosaicConfig, atomic_json, file_sha256


def _load_matched_panel(directory):
    """Validate all evidence before comparison figures can be written."""
    manifest = json.loads((directory/'panel.json').read_text())
    if not isinstance(manifest,dict) or manifest.get('complete') is not True:
        raise ValueError('Panel is incomplete')
    recipe = manifest.get('recipe')
    if not isinstance(recipe,dict):
        raise ValueError('Panel requires a complete sampling recipe')
    versions = (manifest.get('schema_version'),recipe.get('schema_version'),recipe.get('sampling_recipe_version'))
    if any(type(value) is not int or value!=1 for value in versions):
        raise ValueError('Unsupported panel schema or sampling recipe version')
    expected_hash = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    if manifest.get('recipe_hash')!=expected_hash:
        raise ValueError('Panel sampling recipe hash mismatch')
    config = recipe.get('config')
    if not isinstance(config,dict) or set(config)!=set(asdict(MosaicConfig())):
        raise ValueError('Panel requires the complete sampling configuration')
    MosaicConfig(**config).validate()
    if not isinstance(recipe.get('negative_prompt'),str):
        raise ValueError('Panel requires the literal negative prompt')
    for field in ('panel_sha256','adapter_sha256'):
        if not isinstance(recipe.get(field),str) or not re.fullmatch(r'[0-9a-f]{64}',recipe[field]):
            raise ValueError('Panel requires valid source hashes')
    literals, actual = recipe.get('samples'),manifest.get('samples')
    if not isinstance(literals,list) or not literals or not isinstance(actual,list) or len(actual)!=len(literals):
        raise ValueError('Panel must cover every recipe sample exactly once')
    seen, loaded = set(),{}
    for literal,sample in zip(literals,actual):
        if not isinstance(literal,dict) or not isinstance(sample,dict):
            raise ValueError('Panel sample metadata must be objects')
        name = literal.get('id')
        if (not isinstance(name,str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}',name)
            or name in seen or not isinstance(literal.get('prompt'),str) or not literal['prompt'].strip()
            or type(literal.get('seed')) is not int or not 0<=literal['seed']<2**63):
            raise ValueError('Recipe samples require unique safe IDs, prompts and seeds')
        seen.add(name)
        if (not literal.keys()<=sample.keys()
            or json.dumps({key:sample[key] for key in literal},sort_keys=True,allow_nan=False)
               !=json.dumps(literal,sort_keys=True,allow_nan=False)):
            raise ValueError('Panel samples differ from their ordered literal recipe metadata')
        if sample.get('image')!=name+'.png':
            raise ValueError('Panel image must use its safe generated filename')
        path = directory/sample['image']
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError('Panel image must remain inside its panel directory')
        if file_sha256(path)!=sample.get('image_sha256'):
            raise ValueError('Panel image hash mismatch')
        size = config['tile_size']
        if any(type(sample.get(key)) is not int or sample[key]!=size for key in ('width','height')):
            raise ValueError('Panel sample dimensions differ from configured native size')
        with Image.open(path) as source:
            if source.size!=(size,size):
                raise ValueError('Panel image dimensions differ from configured native size')
            loaded[name] = source.convert('RGB')
    if not set(FAMILIES_V3)<=loaded.keys():
        raise ValueError('Contextual assessment requires every root species')
    # Adapter weights and observed runtimes may differ between checkpoints.
    common = {key:recipe[key] for key in ('schema_version','sampling_recipe_version','config',
                                        'negative_prompt','panel_sha256','samples')}
    common['manifest_schema_version'] = manifest['schema_version']
    return manifest,loaded,common


def assess(panels, output):
    panels = list(map(Path,panels))
    if not panels:
        raise ValueError('At least one complete matched panel is required')
    prepared = [_load_matched_panel(directory) for directory in panels]
    common = prepared[0][2]
    fingerprint = json.dumps(common,sort_keys=True,allow_nan=False)
    if any(json.dumps(item[2],sort_keys=True,allow_nan=False)!=fingerprint for item in prepared[1:]):
        raise ValueError('Panels must use identical complete sampling controls and ordered literal samples')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    results, images = [], []
    for directory,(manifest,loaded,_) in zip(panels,prepared):
        samples = []
        for sample in manifest['samples']:
            image = loaded[sample['id']]
            a = np.asarray(image,dtype=np.float32)/255
            width = max(1,image.width//16)
            border = np.concatenate([a[:width].reshape(-1,3),a[-width:].reshape(-1,3),
                a[width:-width,:width].reshape(-1,3),a[width:-width,-width:].reshape(-1,3)])
            samples.append({'species':sample['id'],'image_sha256':sample['image_sha256'],
                'border_channel_std_mean':float(border.std(axis=0).mean()),
                'border_unique_rgb':len(np.unique((border*255).round().astype('uint8'),axis=0))})
        results.append({'panel':str(directory),'panel_record_sha256':file_sha256(directory/'panel.json'),
            'adapter_sha256':manifest['recipe']['adapter_sha256'],'samples':samples,
            'mean_border_channel_std':sum(s['border_channel_std_mean'] for s in samples)/len(samples)})
        images.append(loaded)
        sheet = Image.new('RGB',(6*192,6*216),'white');draw=ImageDraw.Draw(sheet)
        for i,(name,image) in enumerate(loaded.items()):
            x,y = i%6*192,i//6*216
            sheet.paste(image.resize((192,192)),(x,y));draw.text((x+4,y+194),name,fill='black')
        sheet.save(output/f'{directory.name}-all.jpg',quality=93)
    cell, label, top = 256, 100, 30
    sheet = Image.new('RGB',(label+cell*len(images),top+len(FAMILIES_V3)*(cell+12)),'white')
    draw=ImageDraw.Draw(sheet)
    for column,directory in enumerate(map(Path,panels)):
        draw.text((label+column*cell+4,8),directory.name,fill='black')
    for row,name in enumerate(FAMILIES_V3):
        y=top+row*(cell+12);draw.text((4,y+cell//2),name,fill='black')
        for column,loaded in enumerate(images):
            sheet.paste(loaded[name].resize((cell,cell)),(label+column*cell,y))
    sheet.save(output/'roots.jpg',quality=94)
    report={'panel_sha256':common['panel_sha256'],'matched_sampling_recipe':common,'panels':results,
        'interpretation':'Border color variation is a descriptive texture diagnostic. It does not validate scenery realism, anatomy or Pokemon identity; inspect images separately.'}
    atomic_json(output/'texture-metrics.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=assess(args.panels,args.output)
    print(json.dumps({'panels':len(report['panels']),'output':args.output}))
