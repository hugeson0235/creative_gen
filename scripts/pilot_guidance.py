"""Small same-seed diagnostic; compare real pixel-target guidance weights."""
import json
import sys
from dataclasses import replace
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pokemon_mosaic.core import MosaicConfig
from pokemon_mosaic.diffusion import DiffusionBackend


def main():
    run = root / 'artifacts/gallery-v1/charizard/bootstrap'
    old = root / 'artifacts/experiments/charizard-guided-w2-g8'
    output = root / 'runs/guidance-pilot'
    output.mkdir(parents=True, exist_ok=True)
    config = MosaicConfig(**json.loads((run/'run.json').read_text())['config'])
    backend = DiffusionBackend(config, root/'models/pokemon-starters')
    anchor = torch.load(run/'nodes/root/anchor.pt', weights_only=True)
    expanded = F.interpolate(anchor, scale_factor=config.grid, mode='bicubic', align_corners=False)
    with Image.open(run/'nodes/root/target.png') as target:
        target = target.convert('RGB').resize((config.grid*config.tile_size,)*2, Image.Resampling.LANCZOS)
    rows, results = [], []
    for row, col in [(0,0), (2,6), (4,4)]:
        name = f'{row}_{col}'
        tile = json.loads((run/f'nodes/root/tiles/{name}.json').read_text())
        crop = target.crop((col*512,row*512,(col+1)*512,(row+1)*512))
        images = [('Pixel target', crop), ('Bootstrap', Image.open(run/f'nodes/root/tiles/{name}.png').convert('RGB')),
                  ('Old w2 / 8', Image.open(old/f'nodes/root/tiles/{name}.png').convert('RGB'))]
        h,w=anchor.shape[-2:]
        latent = expanded[:,:,row*h:(row+1)*h,col*w:(col+1)*w].contiguous()
        for weight in [.25, .5]:
            guided = replace(config,method='guided',guidance_weight=weight,guidance_steps=5)
            result = backend.sample_tile(latent,tile['identity']['prompt'],tile['seed'],guided,target_image=crop)
            image=backend.decode(result)
            image.save(output/f'{name}-w{weight}.png')
            images.append((f'Pixel w{weight} / 5', image))
        scores = {}
        target_array = np.asarray(crop.resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)/255
        for label, image in images[1:]:
            a=np.asarray(image.resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)/255
            scores[label]=float(np.mean((a-target_array)**2))
        results.append({'tile':name,'mse_64':scores})
        rows.append(images)
        print(json.dumps(results[-1]),flush=True)
    sheet=Image.new('RGB',(5*256,3*284),'#161a20')
    draw=ImageDraw.Draw(sheet)
    for r,images in enumerate(rows):
        for c,(label,image) in enumerate(images):
            draw.text((c*256+6,r*284+5),f'{[(0,0),(2,6),(4,4)][r]} {label}',fill='white')
            sheet.paste(image.resize((256,256),Image.Resampling.LANCZOS),(c*256,r*284+28))
    sheet.save(output/'comparison.jpg',quality=95)
    (output/'results.json').write_text(json.dumps({'tiles':results,'metrics':backend.metrics()},indent=2)+'\n')
    print('Pilot complete',flush=True)


if __name__=='__main__':
    main()
