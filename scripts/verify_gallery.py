"""Acceptance checks over generated recipes and every required artifact (CPU only)."""
import hashlib
import json
import math
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import torch
import torch.nn.functional as F
from PIL import Image, ImageChops

from pokemon_mosaic.core import file_sha256, stable_seed
from pokemon_mosaic.diffusion import tensor_sha256
from pokemon_mosaic.generate import generation_recipe, species_prompt
from pokemon_mosaic.prompts import resolve_tile_context


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _asset(directory, relative):
    path = Path(relative)
    _require(not path.is_absolute() and '..' not in path.parts, f'Unsafe asset path: {relative}')
    resolved = (directory/path).resolve()
    _require(resolved.is_relative_to(directory.resolve()), f'Escaping asset path: {relative}')
    if not resolved.is_file():
        raise FileNotFoundError(f'Missing required artifact: {resolved}')
    return resolved


def _image(path, expected_size=None):
    try:
        with Image.open(path) as image:
            image.load()
            if expected_size:
                _require(image.size == expected_size, f'Wrong visual dimensions: {path}')
            return image.convert('RGB')
    except (OSError, ValueError) as error:
        raise ValueError(f'Invalid visual asset {path}: {error}') from error


def _checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, ValueError, OSError) as error:
        raise ValueError(f'Invalid latent checkpoint: {path}') from error


def validate_run_identity(directory, species, method, catalog, adapter, config, *, pyramids=True, prompt_plan=None, release_sha256=None):
    """Recipe disagreement raises; callers may only resume missing/corrupt assets."""
    directory = Path(directory)
    _require(directory.name == method and directory.parent.name == species,
             'Gallery directory species/method identity mismatch')
    _require(config.method == method, 'Requested method/config identity mismatch')
    adapter = Path(adapter)
    if adapter.is_dir():
        adapter = adapter/'pytorch_lora_weights.safetensors'
    recipe, run_hash = generation_recipe(config, species, catalog, file_sha256(adapter), pyramids=pyramids, prompt_plan=prompt_plan, release_sha256=release_sha256)
    run = json.loads((directory/'run.json').read_text())
    manifest = json.loads((directory/'manifest.json').read_text())
    _require(run == {'run_hash': run_hash, **recipe}, 'Stored run recipe does not match requested identity/current catalog')
    for key in ('config', 'species', 'evolution_path', 'adapter_sha256'):
        _require(manifest.get(key) == recipe[key], f'Manifest {key} recipe identity mismatch')
    if prompt_plan is not None:
        _require(manifest.get('prompts') == recipe['prompts'], 'Manifest explicit prompts mismatch')
    if release_sha256 is not None:
        _require(manifest.get('release_sha256') == release_sha256, 'Manifest release digest mismatch')
    _require(manifest.get('method') == method and manifest.get('run_hash') == run_hash,
             'Manifest method/run-hash recipe identity mismatch')
    _require(manifest.get('root_id') == 'root' and manifest.get('schema_version') == 1,
             'Manifest root/schema identity mismatch')
    target_seed = prompt_plan.get('target_seed',stable_seed(config.seed,species,'target')) if prompt_plan else stable_seed(config.seed,species,'target')
    recorded_seed = manifest.get('target_recipe',{}).get('seed')
    _require(type(recorded_seed) is int and recorded_seed == target_seed,
             'Manifest target seed differs from the requested explicit/derived seed')
    return manifest, run


def verify_run(directory, species, method, catalog, adapter, config, *, pyramids=True, prompt_plan=None, release_sha256=None):
    directory = Path(directory)
    manifest, recipe = validate_run_identity(directory, species, method, catalog, adapter, config, pyramids=pyramids, prompt_plan=prompt_plan, release_sha256=release_sha256)
    _require(manifest.get('complete') is True, 'Manifest is not complete')
    nodes = manifest['nodes']
    _require('root' in nodes and 1 <= len(nodes) <= config.max_nodes, 'Invalid root/node budget')
    entries = {entry['name']: entry for entry in catalog['species']}
    count = 0
    visited = set()
    queue = [('root', species, None, None)]
    while queue:
        node_id, expected_species, parent_id, parent_tile = queue.pop(0)
        _require(node_id not in visited and node_id in nodes, 'Missing/cyclic/duplicated child node')
        visited.add(node_id)
        node = nodes[node_id]
        _require(node['id'] == node_id and node['species'] == expected_species,
                 'Node species/id identity mismatch')
        _require(node['parent_id'] == parent_id and node['parent_tile'] == parent_tile,
                 'Node parent identity mismatch')
        predecessor = entries[expected_species].get('predecessor')
        _require(node['tile_species'] == predecessor, 'Node predecessor does not match current catalog')
        grid = (config.grid if parent_id is None else (config.child_grid or config.grid)) if predecessor else 1
        width = grid*config.tile_size
        _require((node['grid'], node['width'], node['height']) == (grid, width, width), 'Node grid/dimensions mismatch')
        anchor = _checkpoint(_asset(directory, node['anchor']))
        _require(isinstance(anchor, torch.Tensor) and torch.isfinite(anchor).all() and
                 tensor_sha256(anchor) == node['anchor_sha256'], 'Node anchor latent hash mismatch')
        visuals = {}
        for role in ('target', 'preview', 'mosaic'):
            asset = _asset(directory, node[role])
            digest = node['asset_sha256'].get(asset.name)
            _require(digest is not None and file_sha256(asset) == digest, f'Node {role} visual hash mismatch')
            size = (config.tile_size, config.tile_size) if role == 'target' else ((width, width) if role == 'mosaic' else None)
            visuals[role] = _image(asset, size)
        target_canvas = visuals['target'].resize((width, width), Image.Resampling.LANCZOS)
        expected_count = grid*grid if predecessor else 0
        _require(len(node['tiles']) == expected_count, 'Node tile count mismatch')
        coords = set()
        expanded = F.interpolate(anchor.float(), size=(anchor.shape[-2]*grid, anchor.shape[-1]*grid), mode='bicubic', align_corners=False)
        ah, aw = anchor.shape[-2:]
        child_coordinates = []
        for tile in node['tiles']:
            row, col = tile['row'], tile['col']
            _require(isinstance(row, int) and isinstance(col, int) and 0 <= row < grid and 0 <= col < grid and (row,col) not in coords,
                     'Invalid or duplicated tile coordinates')
            coords.add((row,col))
            count += 1
            image_path = _asset(directory, tile['image'])
            latent_path = _asset(directory, tile['latent'])
            _require(file_sha256(image_path) == tile['image_sha256'], 'Tile image hash mismatch')
            _require(file_sha256(latent_path) == tile['checkpoint_sha256'], 'Tile checkpoint hash mismatch')
            image = _image(image_path, (config.tile_size, config.tile_size))
            clean = _checkpoint(latent_path)
            _require(isinstance(clean, torch.Tensor) and torch.isfinite(clean).all() and tensor_sha256(clean) == tile['latent_sha256'], 'Tile latent hash mismatch')
            identity = tile['identity']
            initial = expanded[:, :, row*ah:(row+1)*ah, col*aw:(col+1)*aw].contiguous()
            x, y = col*config.tile_size, row*config.tile_size
            pixel_crop = target_canvas.crop((x,y,x+config.tile_size,y+config.tile_size))
            context = resolve_tile_context(prompt_plan, predecessor, config.seed, node_id, row, col, pixel_crop)
            _require(identity.get('controls',{}) == context['controls'], 'Tile guidance controls mismatch')
            _require(identity['run_hash'] == manifest['run_hash'] and identity['anchor_sha256'] == tensor_sha256(initial)
                     and identity['prompt'] == (context['prompt'] or species_prompt(predecessor)) and identity['seed'] == tile['seed']
                     and tile['seed'] == stable_seed(config.seed, node_id, 'tile', row, col), 'Tile recipe identity mismatch')
            if method == 'guided':
                x, y = col*config.tile_size, row*config.tile_size
                digest = hashlib.sha256(target_canvas.crop((x,y,x+config.tile_size,y+config.tile_size)).tobytes()).hexdigest()
                _require(tile['guidance_target_sha256'] == digest and identity['guidance_target_sha256'] == digest,
                         'Guided pixel-target hash mismatch')
            if tile['child_id']:
                child_id = tile['child_id']
                _require(child_id in nodes, 'Missing child node')
                child = nodes[child_id]
                _require(child['anchor_sha256'] == tile['latent_sha256'], 'Child anchor differs from actual parent latent')
                child_target = _image(_asset(directory, child['target']))
                _require(ImageChops.difference(image, child_target).getbbox() is None, 'Child target pixels differ from parent tile')
                queue.append((child_id, predecessor, node_id, [row, col]))
                child_coordinates.append([row,col])
        _require(node.get('selected_tiles') == child_coordinates, 'Selected child coordinates mismatch')
        pyramid = node.get('pyramid')
        if pyramids:
            _require(pyramid and pyramid.get('levels') and (pyramid['width'],pyramid['height']) == (width,width), 'Missing/invalid pyramid')
            for level in pyramid['levels']:
                tile_size = pyramid['tile_size']
                _require((level['columns'],level['rows']) == (math.ceil(level['width']/tile_size),math.ceil(level['height']/tile_size)), 'Invalid pyramid dimensions')
                for x in range(level['columns']):
                    for y in range(level['rows']):
                        name = level['path_template'].replace('{x}',str(x)).replace('{y}',str(y))
                        _image(_asset(directory,name), (min(tile_size,level['width']-x*tile_size), min(tile_size,level['height']-y*tile_size)))
        else:
            _require(pyramid is None, 'Unexpected pyramid for requested recipe')
    _require(visited == set(nodes), 'Unreachable nodes in manifest')
    return {'manifest': manifest, 'nodes': len(nodes), 'tiles': count}


def verify():
    from scripts.generate_gallery import gallery_config
    catalog = json.loads((root/'data/catalog.json').read_text())
    adapter = root/'models/pokemon-starters/pytorch_lora_weights.safetensors'
    results = []
    for species in ['charizard','venusaur','blastoise']:
        targets = []
        for method in ['bootstrap','guided']:
            directory = root/'artifacts/gallery-v1'/species/method
            result = verify_run(directory,species,method,catalog,adapter,gallery_config(method))
            manifest = result['manifest']
            _require(result['nodes'] == 3 and result['tiles'] == 96, 'Initial gallery node/tile coverage mismatch')
            outer = manifest['nodes']['root']
            targets.append(outer['anchor_sha256'])
            results.append({'species':species,'method':method,'nodes':result['nodes'],'tiles':result['tiles'],
                            'global_mse_64':outer['coarse_mse_64'],'global_psnr_64':outer['coarse_psnr_64'],
                            'metrics':manifest['metrics'],'run_hash':manifest['run_hash'],
                            'manifest_sha256':file_sha256(directory/'manifest.json'),
                            'run_json_sha256':file_sha256(directory/'run.json')})
        _require(targets[0] == targets[1], f'Methods used different targets for {species}')
    output = root/'runs/gallery-v1/verification.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'passed':True,'recipes':results,'total_tiles':sum(r['tiles'] for r in results)},indent=2)+'\n')
    print(json.dumps({'passed':True,'recipes':len(results),'nodes':sum(r['nodes'] for r in results),'tiles':sum(r['tiles'] for r in results),
                      'checks':'full current-catalog recipe identity, node visual/tile/checkpoint hashes, exact child anchors and pixels, guided pixel crops, decoded pyramid assets, common targets'}))
    return results


if __name__ == '__main__':
    verify()
