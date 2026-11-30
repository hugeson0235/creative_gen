"""Actual CPU pack-helper fixtures; synthetic solids never enter the live Site."""
import hashlib,importlib.util,json,subprocess,sys,tempfile,time
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];WORK=ROOT/'runs/photoquilt-portrait-rerender';HELPER=WORK/'pack_family.py';PLAN=WORK/'inputs/plan.json'
plan=json.loads(PLAN.read_bytes());catalog=Path(plan['catalog']);start=time.monotonic()
spec=importlib.util.spec_from_file_location('portrait_pack',HELPER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
scratch=Path(tempfile.mkdtemp(prefix='portrait-pack-fixture-',dir='/dev/shm'));(scratch/'native').mkdir()
results=[]
for family in ('alakazam','jolteon'):
    paths=[];line=plan['paths'][family]
    for i,name in enumerate(reversed(line)):
        image=scratch/'native'/f'{i}-solid.png'
        if not image.exists():Image.new('RGB',(8192,8192),('red','green','blue')[i]).save(image)
        target=plan['portrait_targets'][name];path=scratch/'native'/f'{family}-{name}.json'
        record={'species':name,'tile_species':line[(len(line)-2-i)%len(line)],'mosaic':str(image),'mosaic_sha256':sha(image),'target':target['path'],'target_sha256':target['sha256'],'tile_size':512,'upstream_commit':'60a1b1a3b95f00f47d2c5a82caa9c5976c693194','command':['synthetic CPU fixture; no GPU inference'],'parameters':{'width':8192,'height':8192,'tile_overlap':0,'seed':0},'adapter':{'kind':'full_unet_checkpoint','cumulative_steps':100000,'sha256':'a'*64},'portrait_target':target,'gen1_plan_sha256':sha(PLAN),'synthetic_cpu_fixture':True}
        path.write_text(json.dumps(record));paths.append(path)
    links=scratch/f'{family}-links.json';links.write_text(json.dumps({'links':([[0,0],[7,9],[14,6]] if len(line)==3 else [[2,3],[4,5]])}))
    output=scratch/f'{family}-pack';args=[sys.executable,'-B',str(HELPER),'--family',family,'--catalog',str(catalog),'--plan',str(PLAN),'--links',str(links),'--output',str(output),'--quality','12','--speed','6']
    for path in paths:args.extend(['--run',str(path)])
    subprocess.run(args,check=True,stdout=(scratch/f'{family}-first.log').open('w'))
    receipt=json.loads((output/'receipt.json').read_bytes());assert receipt['family']==family and receipt['line']==line and receipt['tiles']==256*len(line) and receipt['packs']['tile_packs']==16*len(line)
    assert receipt['canonical_views'].get('eevee') is None if family=='jolteon' else 'kadabra' in receipt['canonical_views']
    subprocess.run(args,check=True,stdout=(scratch/f'{family}-cache.log').open('w'))
    cache=json.loads((scratch/f'{family}-cache.log').read_bytes());assert cache['cache_hit'] is True
    inputs,_,_,_=m.prepare(family,catalog,PLAN,paths,links,12,6);m.verify_pack(output,inputs)
    asset=next((output/'data').rglob('packs/*.bin'));saved=asset.read_bytes();asset.write_bytes(saved+b'corrupt')
    try:m.verify_pack(output,inputs)
    except ValueError:pass
    else:raise AssertionError('Corrupt pack was accepted')
    asset.write_bytes(saved);m.verify_pack(output,inputs)
    changed=dict(inputs,quality=13)
    try:m.verify_pack(output,changed)
    except ValueError:pass
    else:raise AssertionError('Changed cache inputs were accepted')
    results.append({'family':family,'line':line,'tiles':receipt['tiles'],'packs':receipt['packs']['tile_packs'],'receipt_sha256':sha(output/'receipt.json'),'cache_hit_verified':True,'corrupt_pack_rejected':True,'changed_input_rejected':True,'files':len(receipt['files']),'output':str(output)})
    print(json.dumps(results[-1]),flush=True)
report={'complete':True,'scope':'Synthetic solid8192 native mosaics bound to actual plan portrait PNGs; no GPU/live assets/publication','helper_sha256':sha(HELPER),'plan_sha256':sha(PLAN),'scratch':str(scratch),'results':results,'elapsed_seconds':time.monotonic()-start}
(WORK/'pack-fixture-report.json').open('x').write(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
