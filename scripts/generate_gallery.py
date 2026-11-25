"""Generate six starter mosaics sequentially; skip only verified complete recipes."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from pokemon_mosaic.core import MosaicConfig


def gallery_config(method):
    weight, guided_steps = (2.0,8) if method == 'bootstrap' else (0.5,5)
    return MosaicConfig(method=method,grid=8,child_grid=4,steps=30,tile_size=512,strength=.65,
                        expansion_fraction=.03125,max_nodes=3,guidance_weight=weight,guidance_steps=guided_steps)


def completed_output(directory, species, method, catalog, adapter, config, *, pyramids=True):
    """None means generate/resume; recipe disagreement is an explicit error."""
    from scripts.verify_gallery import validate_run_identity, verify_run
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    if not manifest_path.is_file():
        return None
    # Identity is checked before deciding whether a complete flag is meaningful.
    # Do not disguise copied/stale output as missing assets and overwrite it.
    manifest, _ = validate_run_identity(directory,species,method,catalog,adapter,config,pyramids=pyramids)
    if manifest.get('complete') is not True:
        return None
    try:
        return verify_run(directory,species,method,catalog,adapter,config,pyramids=pyramids)['manifest']
    except (ValueError, OSError, KeyError, RuntimeError, EOFError):
        # Image-free research bundles intentionally retain metadata but omit image
        # and latent artifacts. A complete flag alone must never skip rebuilding.
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--species',nargs='+',choices=['charizard','venusaur','blastoise'],default=['charizard','venusaur','blastoise'])
    parser.add_argument('--methods',nargs='+',choices=['bootstrap','guided'],default=['bootstrap','guided'])
    args = parser.parse_args()
    logs = root/'runs/gallery-v1'
    logs.mkdir(parents=True,exist_ok=True)
    catalog_path = root/'data/catalog.json'
    catalog = json.loads(catalog_path.read_text())
    adapter = root/'models/pokemon-starters'
    completed = []
    for species in args.species:
        for method in args.methods:
            output = root/'artifacts/gallery-v1'/species/method
            config = gallery_config(method)
            manifest = completed_output(output,species,method,catalog,adapter,config)
            if manifest is not None:
                completed.append({'species':species,'method':method,'output':str(output),'metrics':manifest['metrics']})
                print('ALREADY COMPLETE',species,method,flush=True)
                continue
            command = [sys.executable,'-m','pokemon_mosaic.generate','--species',species,
                       '--method',method,'--adapter','models/pokemon-starters','--output',str(output),
                       '--catalog','data/catalog.json','--grid','8','--child-grid','4','--steps','30',
                       '--tile-size','512','--strength','0.65','--expansion-fraction','0.03125','--max-nodes','3',
                       '--guidance-weight',str(config.guidance_weight),'--guidance-steps',str(config.guidance_steps)]
            started = time.time()
            active = {'species':species,'method':method,'started':started}
            (logs/'progress.json').write_text(json.dumps({'active':active,'completed':completed},indent=2))
            print('START/RESUME',species,method,flush=True)
            with (logs/f'{species}-{method}.log').open('a',buffering=1) as log:
                process = subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                try:
                    while True:
                        try:
                            code = process.wait(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            tiles = len(list(output.glob('nodes/*/tiles/*.png')))
                            print('PROGRESS',species,method,f'{tiles}/96 tiles',f'{time.time()-started:.0f}s',flush=True)
                except BaseException:
                    process.terminate()
                    process.wait()
                    raise
            if code:
                print((logs/f'{species}-{method}.log').read_text()[-5000:],flush=True)
                raise SystemExit(code)
            manifest = completed_output(output,species,method,catalog,adapter,config)
            if manifest is None:
                raise ValueError(f'Generator exited without verified complete artifacts: {output}')
            completed.append({'species':species,'method':method,'output':str(output),'metrics':manifest['metrics']})
            (logs/'progress.json').write_text(json.dumps({'active':None,'completed':completed},indent=2))
            print('COMPLETE',species,method,f'{time.time()-started:.1f}s',flush=True)
    print('Selected gallery runs complete',flush=True)


if __name__ == '__main__':
    main()
