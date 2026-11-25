"""Generate resumable sparse evolution mosaics and a viewer-compatible manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
import math
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .core import MosaicConfig, atomic_json, file_sha256, stable_seed
from .diffusion import DiffusionBackend, tensor_sha256
from .export import atomic_image, export_node
from .prompts import validate_prompt_plan, resolve_tile_context


def species_prompt(species):
    return f'A clean detailed illustration of {species}, a Pokemon character, full body, centered composition, simple background'


def select_expansions(grid, fraction, master_seed, node_id):
    if fraction == 0:
        return []
    count = min(grid*grid, max(1, math.floor(grid*grid*fraction)))
    coordinates = [(row, col) for row in range(grid) for col in range(grid)]
    return sorted(coordinates, key=lambda rc: stable_seed(master_seed, node_id, 'expand', *rc))[:count]


def _adapter_file(adapter):
    adapter = Path(adapter)
    if adapter.is_dir():
        adapter = adapter/'pytorch_lora_weights.safetensors'
    if not adapter.is_file():
        raise FileNotFoundError(f'Trained adapter not found: {adapter}')
    return adapter


def _save_tensor(path, tensor):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(tensor.detach().cpu().contiguous(), temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load_tensor(path, expected_hash=None):
    tensor = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
        raise ValueError('Invalid latent checkpoint')
    if expected_hash and tensor_sha256(tensor) != expected_hash:
        raise ValueError('Latent checkpoint hash mismatch')
    return tensor


def _cached_target(backend, config, prompt, seed, adapter_hash, cache, *, negative_prompt=None):
    # Method, strength, tile grid and recursion deliberately excluded. Steps are
    # included because they change generation of the target itself.
    recipe = {'model': config.model, 'revision': config.revision, 'adapter_sha256': adapter_hash,
              'prompt': prompt, 'seed': seed, 'size': config.tile_size, 'steps': config.steps,
              'guidance': config.guidance, 'target_recipe_version': 1}
    if negative_prompt is not None:
        recipe['negative_prompt'] = negative_prompt
        recipe['target_recipe_version'] = 2
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    path, metadata = Path(cache)/f'{key}.pt', Path(cache)/f'{key}.json'
    if metadata.is_file() and path.is_file():
        try:
            record = json.loads(metadata.read_text())
            if record['recipe'] == recipe and file_sha256(path) == record['file_sha256']:
                return _load_tensor(path, record['latent_sha256']), recipe
        except (ValueError, KeyError, RuntimeError, OSError, EOFError):
            pass
    target = backend.sample_target(prompt, seed).detach().cpu()
    _save_tensor(path, target)
    atomic_json(metadata, {'recipe': recipe, 'latent_sha256': tensor_sha256(target),
                           'file_sha256': file_sha256(path)})
    return target, recipe


def _tile_spec(anchor, prompt, seed, config, output, node_id, row, col, run_hash,
               *, target_image=None, controls=None):
    relative = f'nodes/{node_id}/tiles/{row}_{col}'
    checkpoint = Path(output)/(relative+'.pt')
    image_path = Path(output)/(relative+'.png')
    sidecar = Path(output)/(relative+'.json')
    identity = {'run_hash': run_hash, 'anchor_sha256': tensor_sha256(anchor),
                'prompt': prompt, 'seed': seed}
    if controls:
        identity['controls'] = controls
    if config.method == 'guided':
        if target_image is None:
            raise ValueError('Guided tile requires its actual global pixel crop')
        identity['guidance_target_sha256'] = hashlib.sha256(target_image.convert('RGB').tobytes()).hexdigest()
    return relative, checkpoint, image_path, sidecar, identity


def _cached_tile(spec):
    _, checkpoint, image_path, sidecar, identity = spec
    if sidecar.is_file() and checkpoint.is_file() and image_path.is_file():
        try:
            record = json.loads(sidecar.read_text())
            if (record['identity'] == identity and
                    file_sha256(checkpoint) == record['checkpoint_sha256'] and
                    file_sha256(image_path) == record['image_sha256']):
                clean = _load_tensor(checkpoint, record['latent_sha256'])
                return clean, record, True
        except (ValueError, KeyError, RuntimeError, OSError, EOFError):
            pass
    return None


def _tile(backend, anchor, prompt, seed, config, output, node_id, row, col, run_hash,
          *, target_image=None, controls=None, precomputed_clean=None):
    spec = _tile_spec(anchor,prompt,seed,config,output,node_id,row,col,run_hash,
                      target_image=target_image,controls=controls)
    cached = _cached_tile(spec)
    if cached is not None:
        return cached
    relative, checkpoint, image_path, sidecar, identity = spec
    kwargs = {'target_image': target_image} if config.method == 'guided' else {}
    kwargs.update(controls or {})
    clean = (backend.sample_tile(anchor,prompt,seed,config,**kwargs)
             if precomputed_clean is None else precomputed_clean).detach().cpu()
    if not torch.isfinite(clean).all():
        raise FloatingPointError('Backend returned a nonfinite tile')
    image = backend.decode(clean)
    if image.size != (config.tile_size, config.tile_size):
        raise ValueError(f'Decoded tile is {image.size}; expected {config.tile_size} square')
    _save_tensor(checkpoint, clean)
    atomic_image(image_path, image)
    record = {'row': row, 'col': col, 'image': relative+'.png', 'latent': relative+'.pt',
              'seed': seed, 'child_id': None, 'latent_sha256': tensor_sha256(clean),
              'checkpoint_sha256': file_sha256(checkpoint), 'image_sha256': file_sha256(image_path),
              'identity': identity}
    if config.method == 'guided':
        record['guidance_target_sha256'] = identity['guidance_target_sha256']
    atomic_json(sidecar, record)
    return clean, record, False


def generation_recipe(config, species, catalog, adapter_hash, *, pyramids=True, prompt_plan=None, release_sha256=None):
    """Pure requested identity; keep serialization stable for existing run hashes."""
    config.validate()
    entries = {entry['name']: entry for entry in catalog['species']}
    if species not in entries:
        raise ValueError(f'Species absent from catalog: {species}')
    # Resolve/validate ancestry before loading a model or consuming GPU time.
    path, current = [], species
    while current is not None:
        if current in path or current not in entries:
            raise ValueError('Catalog contains a missing or cyclic predecessor')
        path.append(current)
        current = entries[current].get('predecessor')
    recipe = {'config': asdict(config), 'species': species, 'evolution_path': path,
              'adapter_sha256': adapter_hash,
              'generation_version': 2 if config.method == 'guided' else 1, 'pyramids': pyramids}
    if prompt_plan is not None:
        recipe['prompts'] = validate_prompt_plan(prompt_plan, path)
        recipe['generation_version'] = 3
    if release_sha256 is not None:
        if len(release_sha256) != 64 or any(c not in '0123456789abcdef' for c in release_sha256):
            raise ValueError('release_sha256 must be a lowercase SHA256 digest')
        recipe['release_sha256'] = release_sha256
    run_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    return recipe, run_hash


def generate_mosaic(config, species, catalog, adapter, output, *, backend=None,
                    target_cache=None, pyramids=True, prompt_plan=None, release_sha256=None):
    config.validate()
    output = Path(output)
    adapter = _adapter_file(adapter)
    adapter_hash = file_sha256(adapter)
    recipe, run_hash = generation_recipe(config, species, catalog, adapter_hash, pyramids=pyramids, prompt_plan=prompt_plan, release_sha256=release_sha256)
    path = recipe['evolution_path']
    entries = {entry['name']: entry for entry in catalog['species']}
    state_path = output/'run.json'
    if state_path.is_file() and json.loads(state_path.read_text()).get('run_hash') != run_hash:
        raise ValueError('Output belongs to a different configuration/adapter; use a new directory')
    atomic_json(state_path, {'run_hash': run_hash, **recipe})
    prompt_plan = recipe.get('prompts')
    prompt_for = (lambda name: prompt_plan['species'][name]) if prompt_plan else species_prompt
    negative_prompt = prompt_plan['negative_prompt'] if prompt_plan else None
    backend = backend or DiffusionBackend(config, adapter, **({'negative_prompt':negative_prompt} if prompt_plan else {}))
    started = time.monotonic()
    root_seed = prompt_plan.get('target_seed', stable_seed(config.seed, species, 'target')) if prompt_plan else stable_seed(config.seed, species, 'target')
    anchor, target_recipe = _cached_target(backend, config, prompt_for(species), root_seed,
                                          adapter_hash, target_cache or output.parent/'.target-cache', negative_prompt=negative_prompt)
    manifest = {'schema_version': 1, 'root_id': 'root', 'method': config.method, 'species': species,
                'config': asdict(config), 'adapter_sha256': adapter_hash, 'run_hash': run_hash,
                'evolution_path': path, 'target_recipe': target_recipe, 'metrics': {}, 'nodes': {}}
    if prompt_plan:
        manifest['prompts'] = prompt_plan
    if release_sha256:
        manifest['release_sha256'] = release_sha256
    pending = [('root', species, None, None, anchor)]
    created = 1
    generated_tiles = resumed_tiles = sampled_tiles = recomputed_cached_tiles = 0
    while pending:
        node_id, node_species, parent_id, parent_tile, node_anchor = pending.pop(0)
        tile_species = entries[node_species].get('predecessor')
        node_directory = output/'nodes'/node_id
        _save_tensor(node_directory/'anchor.pt', node_anchor)
        target = backend.decode(node_anchor)
        node_grid = config.grid if parent_id is None else (config.child_grid or config.grid)
        node = {'id': node_id, 'species': node_species, 'tile_species': tile_species,
                'parent_id': parent_id, 'parent_tile': parent_tile,
                'anchor_sha256': tensor_sha256(node_anchor), 'anchor': f'nodes/{node_id}/anchor.pt',
                'grid': node_grid if tile_species else 1, 'tiles': [], 'selected_tiles': []}
        if tile_species:
            height, width = node_anchor.shape[-2:]
            expanded = F.interpolate(node_anchor.float(), size=(height*node_grid, width*node_grid),
                                     mode='bicubic', align_corners=False)
            target_canvas = (target.convert('RGB').resize(
                (node_grid*config.tile_size, node_grid*config.tile_size), Image.Resampling.LANCZOS)
                if config.method == 'guided' or (prompt_plan and 'tile_context' in prompt_plan) else None)
            may_recurse = entries[tile_species].get('predecessor') is not None
            selected = set(select_expansions(node_grid, config.expansion_fraction, config.seed, node_id)) if may_recurse else set()
            def tile_requests():
                for row in range(node_grid):
                    for col in range(node_grid):
                        initial = expanded[:, :, row*height:(row+1)*height, col*width:(col+1)*width].contiguous()
                        tile_seed = stable_seed(config.seed,node_id,'tile',row,col)
                        pixel_crop = (target_canvas.crop((col*config.tile_size,row*config.tile_size,
                            (col+1)*config.tile_size,(row+1)*config.tile_size)) if target_canvas is not None else None)
                        context = resolve_tile_context(prompt_plan,tile_species,config.seed,node_id,row,col,pixel_crop)
                        yield {'anchor':initial,'prompt':context['prompt'] or prompt_for(tile_species),
                               'seed':tile_seed,'row':row,'col':col,'target_image':pixel_crop,
                               'controls':context['controls']}
            requests = iter(tile_requests())
            batch_size = prompt_plan.get('tile_batching',{}).get('size',1) if prompt_plan else 1
            while group := list(islice(requests,batch_size)):
                computed = [None] * len(group)
                cached = [None] * len(group)
                sampled_group = False
                if batch_size > 1:
                    states = [_tile_spec(item['anchor'],item['prompt'],item['seed'],config,output,
                        node_id,item['row'],item['col'],run_hash,target_image=item['target_image'],
                        controls=item['controls']) for item in group]
                    cached = [_cached_tile(state) for state in states]
                    if any(value is None for value in cached):
                        # Recompute the original complete coordinate group, even
                        # if only one member needs repair. _tile retains valid
                        # persisted members and their selected-child anchors.
                        computed = backend.sample_tiles([item['anchor'] for item in group],
                            [item['prompt'] for item in group],[item['seed'] for item in group],config,
                            target_images=([item['target_image'] for item in group] if config.method == 'guided' else None),
                            controls=[item['controls'] for item in group])
                        if len(computed) != len(group) or any(not isinstance(value,torch.Tensor) for value in computed):
                            raise ValueError('Batched backend returned invalid tile outputs/count')
                        sampled_group = True
                        sampled_tiles += len(group)
                for index,(item,precomputed) in enumerate(zip(group,computed)):
                    row,col = item['row'],item['col']
                    if batch_size > 1 and not sampled_group:
                        clean,tile,resumed = cached[index]
                    else:
                        clean, tile, resumed = _tile(backend,item['anchor'],item['prompt'],item['seed'],
                                                config, output, node_id, row, col, run_hash,
                                                target_image=item['target_image'],controls=item['controls'],
                                                precomputed_clean=precomputed)
                    resumed_tiles += int(resumed)
                    generated_tiles += int(not resumed)
                    if batch_size == 1:
                        sampled_tiles += int(not resumed)
                    elif sampled_group and resumed:
                        recomputed_cached_tiles += 1
                    if (row, col) in selected and created < config.max_nodes:
                        child_id = f'{node_id}-{row}-{col}'
                        tile['child_id'] = child_id
                        node['selected_tiles'].append([row, col])
                        pending.append((child_id, tile_species, node_id, [row, col], clean))
                        created += 1
                    node['tiles'].append(tile)
        node.update(export_node(output, node_id, target, node['tiles'], node['grid'],
                                config.tile_size, pyramids=pyramids))
        manifest['nodes'][node_id] = node
        atomic_json(output/'manifest.json', manifest)
    metrics = backend.metrics() if hasattr(backend, 'metrics') else {}
    metrics.update(elapsed_seconds=time.monotonic()-started, generated_tiles=generated_tiles,
                   resumed_tiles=resumed_tiles,sampled_tiles=sampled_tiles,
                   recomputed_cached_tiles=recomputed_cached_tiles,node_count=len(manifest['nodes']))
    manifest['metrics'] = metrics
    manifest['complete'] = True
    atomic_json(output/'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--species', required=True)
    parser.add_argument('--method', choices=['bootstrap', 'guided'], default='bootstrap')
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog.json'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grid', type=int, default=4)
    parser.add_argument('--child-grid', type=int, default=None)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--tile-size', type=int, default=512)
    parser.add_argument('--strength', type=float, default=.65)
    parser.add_argument('--guidance', type=float, default=7.5)
    parser.add_argument('--expansion-fraction', type=float, default=.125)
    parser.add_argument('--max-nodes', type=int, default=3)
    parser.add_argument('--guidance-weight', type=float, default=.5)
    parser.add_argument('--guidance-steps', type=int, default=5)
    parser.add_argument('--target-cache', type=Path)
    parser.add_argument('--no-pyramids', action='store_true')
    parser.add_argument('--prompt-plan', type=Path, help='Explicit versioned JSON prompts and negative prompt')
    parser.add_argument('--release-sha256', help='Digest of the explicit release recipe')
    args = parser.parse_args()
    config = MosaicConfig(**{key: getattr(args, key) for key in (
        'method','seed','grid','child_grid','steps','tile_size','strength','guidance',
        'expansion_fraction','max_nodes','guidance_weight','guidance_steps')})
    manifest = generate_mosaic(config, args.species, json.loads(args.catalog.read_text()),
                               args.adapter, args.output, target_cache=args.target_cache,
                               pyramids=not args.no_pyramids, prompt_plan=json.loads(args.prompt_plan.read_text()) if args.prompt_plan else None, release_sha256=args.release_sha256)
    print(json.dumps({'manifest': str(args.output/'manifest.json'), 'metrics': manifest['metrics']}, indent=2))


if __name__ == '__main__':
    main()
