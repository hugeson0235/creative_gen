"""Measure background obedience and assemble same-prompt checkpoint evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def analyze(panels, recipe_path, output):
    recipe=json.loads(Path(recipe_path).read_text())
    backgrounds={species:color for plan in recipe['prompts'].values() for species,color in plan['backgrounds'].items()}
    roots=recipe['species']
    records=[]; images=[]; common=None
    for directory in map(Path,panels):
        manifest=json.loads((directory/'panel.json').read_text())
        assert manifest['complete'] is True
        panel_sha=manifest['recipe']['panel_sha256']
        if common is None:common=panel_sha
        assert common==panel_sha,'Comparisons require the identical prompt/seed panel'
        row=[];loaded={}
        for sample in manifest['samples']:
            path=directory/sample['image'];raw=path.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==sample['image_sha256']
            with Image.open(path) as source:image=source.convert('RGB')
            loaded[sample['id']]=image
            a=np.asarray(image,dtype=np.float32)
            width=max(1,image.width//32)
            border=np.concatenate([a[:width].reshape(-1,3),a[-width:].reshape(-1,3),a[width:-width,:width].reshape(-1,3),a[width:-width,-width:].reshape(-1,3)])
            color=backgrounds[sample['id']]
            target=np.array([int(color['hex'][i:i+2],16) for i in (1,3,5)],dtype=np.float32)
            row.append({'species':sample['id'],'background':color,'border_rgb_median':np.median(border,axis=0).tolist(),
                        'border_target_mae':float(np.abs(border-target).mean()/255),
                        'border_rgb_std':float(border.std(axis=0).mean()/255),
                        'border_fraction_within_32':float((np.abs(border-target).max(axis=1)<32).mean()),
                        'image_sha256':sample['image_sha256']})
        records.append({'panel':str(directory),'adapter_sha256':manifest['recipe']['adapter_sha256'],
                        'panel_record_sha256':hashlib.sha256((directory/'panel.json').read_bytes()).hexdigest(),
                        'mean_border_target_mae':sum(x['border_target_mae'] for x in row)/len(row),'samples':row})
        images.append(loaded)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cell=256;label=100;top=42
    canvas=Image.new('RGB',(label+len(images)*cell,top+len(roots)*(cell+8)),'white');draw=ImageDraw.Draw(canvas)
    for column,panel in enumerate(panels):draw.text((label+column*cell+6,12),Path(panel).name,fill='black')
    for row,root in enumerate(roots):
        draw.text((8,top+row*(cell+8)+cell//2),root.title(),fill='black')
        for column,loaded in enumerate(images):canvas.paste(loaded[root].resize((cell,cell),Image.Resampling.LANCZOS),(label+column*cell,top+row*(cell+8)))
    canvas.save(output/'roots.jpg',quality=95)
    for directory,loaded in zip(map(Path,panels),images):
        sheet=Image.new('RGB',(4*cell,math.ceil(len(loaded)/4)*(cell+24)),'white');d=ImageDraw.Draw(sheet)
        for i,(name,image) in enumerate(loaded.items()):
            x,y=(i%4)*cell,(i//4)*(cell+24);d.text((x+6,y+4),name,fill='black');sheet.paste(image.resize((cell,cell),Image.Resampling.LANCZOS),(x,y+24))
        sheet.save(output/f'{directory.name}-all.jpg',quality=95)
    report={'panel_sha256':common,'interpretation':'Border RGB diagnostics measure requested plain-background consistency, not Pokemon identity or a formal recognition score.','panels':records}
    (output/'background-metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({r['panel']:r['mean_border_target_mae'] for r in records},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--panels',nargs='+',required=True);p.add_argument('--recipe',default='recipes/gallery-v2.json');p.add_argument('--output',required=True);a=p.parse_args();analyze(a.panels,a.recipe,a.output)
