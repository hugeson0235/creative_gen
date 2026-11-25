"""Hash-check matched generated panels and measure background texture, not identity."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pokemon_mosaic.contextual import FAMILIES_V3
from pokemon_mosaic.core import atomic_json, file_sha256


def assess(panels, output):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    results, images, common = [], [], None
    for directory in map(Path,panels):
        manifest = json.loads((directory/'panel.json').read_text())
        if manifest.get('complete') is not True:
            raise ValueError('Panel is incomplete')
        panel_sha = manifest['recipe']['panel_sha256']
        if common is not None and common != panel_sha:
            raise ValueError('Panels must use identical prompts and seeds')
        common = panel_sha
        loaded, samples = {}, []
        for sample in manifest['samples']:
            path = directory/sample['image']
            if file_sha256(path) != sample['image_sha256']:
                raise ValueError('Panel image hash mismatch')
            with Image.open(path) as source:
                image = source.convert('RGB')
            loaded[sample['id']] = image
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
    report={'panel_sha256':common,'panels':results,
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
