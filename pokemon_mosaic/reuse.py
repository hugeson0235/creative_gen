"""Explicit, CPU-only root reuse between independently verified releases.

Run ``python -m pokemon_mosaic.reuse --source-recipe recipes/donor.json
--destination-recipe recipes/recipient.json [--species NAME --method guided]``.
The recipient run is deliberately incomplete; normal release generation resumes
the imported root tiles and samples every descendant under its new geometry.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import torch.nn.functional as F

from .core import atomic_json, file_sha256, stable_seed
from .generate import _cached_tile, _load_tensor, _tile_spec
from .prompts import resolve_tile_context
from .release import (PROJECT_ROOT, _assert_tree, _current, _identity, _path, _source_keys,
                      _verify_run, expected_tree, load_release)


def _checked_path(root, relative, *, file=False):
    """Use the release's containment and no-symlink policy for run assets too."""
    return _path(Path(root), str(relative), exists=file)


def _run_directory(release, species, method):
    path = release.run_path(species, method)
    return _checked_path(release.root, path.relative_to(release.root))


def _equivalent_recipe(source, destination):
    left, right = deepcopy(source), deepcopy(destination)
    for recipe in (left, right):
        recipe.pop('run_hash')
        recipe.pop('release_sha256')
        recipe['config'].pop('child_grid')
    if left != right:
        raise ValueError('Root inference inputs differ: configuration, prompts, batching, model, adapter or ancestry')
    return left


def _target_cache(release, config, plan, manifest, root_node):
    seed = plan.get('target_seed', stable_seed(config.seed, manifest['species'], 'target'))
    recipe = {'model': config.model, 'revision': config.revision,
              'adapter_sha256': release.data['adapter_sha256'],
              'prompt': plan['species'][manifest['species']], 'seed': seed,
              'size': config.tile_size, 'steps': config.steps, 'guidance': config.guidance,
              'target_recipe_version': 2, 'negative_prompt': plan['negative_prompt']}
    if manifest['target_recipe'] != recipe:
        raise ValueError('Donor target recipe differs from its effective sampling inputs')
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    directory = release.path('output_root') / '.target-cache'
    metadata = _checked_path(release.root, (directory / (key + '.json')).relative_to(release.root), file=True)
    checkpoint = _checked_path(release.root, (directory / (key + '.pt')).relative_to(release.root), file=True)
    record = json.loads(metadata.read_text())
    if (record.get('recipe') != recipe or record.get('file_sha256') != file_sha256(checkpoint)
            or record.get('latent_sha256') != root_node['anchor_sha256']):
        raise ValueError('Donor shared target cache recipe/file/anchor mismatch')
    _load_tensor(checkpoint, root_node['anchor_sha256'])
    return recipe, {path.name: (path, file_sha256(path)) for path in (metadata, checkpoint)}


def _root_import(source, destination, species, method, manifest, source_run, destination_run):
    """Reconstruct identities from actual native anchor and target, not old IDs."""
    config = destination.config(method)
    plan = destination_run['prompts']
    directory = _run_directory(source, species, method)
    node = deepcopy(manifest['nodes']['root'])
    files, sidecars, old_sidecars = {}, {}, {}

    def add(relative, expected=None):
        if not Path(relative).is_relative_to('nodes/root'):
            raise ValueError('Imported asset must belong to the root node')
        path = _checked_path(directory, relative, file=True)
        digest = file_sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Donor asset changed during import: {relative}')
        files[relative] = (path, digest)
        return path

    anchor_path = add(node['anchor'])
    anchor = _load_tensor(anchor_path, node['anchor_sha256'])
    for role in ('target', 'preview', 'mosaic'):
        add(node[role], node['asset_sha256'][Path(node[role]).name])
    if node.get('pyramid'):
        for level in node['pyramid']['levels']:
            for x in range(level['columns']):
                for y in range(level['rows']):
                    add(level['path_template'].replace('{x}', str(x)).replace('{y}', str(y)))
    with Image.open(directory / node['target']) as target:
        target_canvas = target.convert('RGB').resize(
            (config.grid * config.tile_size, config.grid * config.tile_size), Image.Resampling.LANCZOS)
    height, width = anchor.shape[-2:]
    expanded = F.interpolate(anchor.float(), size=(height * config.grid, width * config.grid),
                             mode='bicubic', align_corners=False)
    node['selected_tiles'] = []
    for tile in node['tiles']:
        row, col = tile['row'], tile['col']
        if type(row) is not int or type(col) is not int:
            raise ValueError('Donor root tile coordinates must be canonical integers')
        initial = expanded[:, :, row * height:(row + 1) * height,
                           col * width:(col + 1) * width].contiguous()
        crop = target_canvas.crop((col * config.tile_size, row * config.tile_size,
                                  (col + 1) * config.tile_size, (row + 1) * config.tile_size))
        context = resolve_tile_context(plan, node['tile_species'], config.seed, 'root', row, col, crop)
        prompt = context['prompt'] or plan['species'][node['tile_species']]
        seed = stable_seed(config.seed, 'root', 'tile', row, col)
        arguments = dict(target_image=crop, controls=context['controls'])
        donor_spec = _tile_spec(initial, prompt, seed, source.config(method), directory,
                                'root', row, col, source_run['run_hash'], **arguments)
        recipient_spec = _tile_spec(initial, prompt, seed, config,
            destination.run_path(species, method), 'root', row, col, destination_run['run_hash'], **arguments)
        relative, _, _, sidecar_path, identity = donor_spec
        if (tile['image'] != relative + '.png' or tile['latent'] != relative + '.pt'
                or tile['seed'] != seed or tile['identity'] != identity):
            raise ValueError('Donor root tile does not match its reconstructed inference identity')
        expected_record = deepcopy(tile)
        expected_record['child_id'] = None
        sidecar = _checked_path(directory, sidecar_path.relative_to(directory), file=True)
        if json.loads(sidecar.read_text()) != expected_record or _cached_tile(donor_spec) is None:
            raise ValueError('Donor root sidecar/checkpoint/image does not match its manifest identity')
        old_sidecars[str(sidecar.relative_to(directory))] = file_sha256(sidecar)
        add(tile['image'], tile['image_sha256'])
        add(tile['latent'], tile['checkpoint_sha256'])
        tile['identity'] = recipient_spec[-1]
        tile['child_id'] = None
        sidecars[relative + '.json'] = deepcopy(tile)
    return node, files, sidecars, old_sidecars


def _copy_checked(source, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as reader, target.open('xb') as writer:
        shutil.copyfileobj(reader, writer)
    if file_sha256(target) != digest or file_sha256(source) != digest:
        raise ValueError(f'Donor asset changed while copying: {source}')


def _publish_directory(source, destination):
    """Linux atomic rename with NOREPLACE, including an occupied empty directory."""
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, 'renameat2', None)
    if rename is None:
        raise OSError('Root import requires atomic renameat2(RENAME_NOREPLACE) support')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise ValueError(f'Destination is occupied; refusing to replace it: {destination}')
        raise OSError(code, os.strerror(code), str(destination))


def import_roots(source_release, destination_release, species, method):
    """Import byte-identical root tiles, proving their recipient resume identities.

    Both arguments are loaded ``Release`` instances. All donor nodes pass the
    stock verifier; only the root and the validated shared target are copied.
    Existing runs (including empty directories) and conflicting cache files are
    rejected. Validated persistent cache entries remain available after failed
    run publication for other adopters and retries; only owned staging is cleaned.
    The returned receipt is also stored as ``root-reuse.json``.
    """
    source, destination = _current(source_release), _current(destination_release)
    source_output, destination_output = source.path('output_root'), destination.path('output_root')
    if (source_output.is_relative_to(destination_output)
            or destination_output.is_relative_to(source_output)):
        raise ValueError('Source and destination output trees overlap')
    source_directory = _run_directory(source, species, method)
    destination_directory = _run_directory(destination, species, method)
    if destination_directory.exists():
        raise ValueError(f'Destination is occupied: {destination_directory}')
    source_run, destination_run = _identity(source, species, method), _identity(destination, species, method)
    common_recipe = _equivalent_recipe(source_run, destination_run)
    if not source_directory.is_dir():
        raise ValueError('Donor run does not exist')
    for path in source_directory.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f'Unsafe donor asset: {path}')
    source_hashes = {name: file_sha256(_checked_path(source_directory, name, file=True))
                     for name in ('manifest.json', 'run.json')}
    verified = _verify_run(source, species, method)
    manifest = verified['manifest']
    _assert_tree(source, species, method, manifest)
    root_node, files, sidecars, donor_sidecars = _root_import(
        source, destination, species, method, manifest, source_run, destination_run)
    target_recipe, cache_files = _target_cache(source, source.config(method), source_run['prompts'], manifest, root_node)
    cache_directory = _checked_path(destination.root,
        (destination_output / '.target-cache').relative_to(destination.root))
    for name, (_, digest) in cache_files.items():
        existing = _checked_path(destination.root, (cache_directory / name).relative_to(destination.root))
        if existing.exists() and (not existing.is_file() or file_sha256(existing) != digest):
            raise ValueError(f'Destination target cache is occupied by different bytes: {existing}')
    partial = {'schema_version': 1, 'root_id': 'root', 'method': method, 'species': species,
               'config': destination_run['config'], 'adapter_sha256': destination_run['adapter_sha256'],
               'run_hash': destination_run['run_hash'], 'evolution_path': destination_run['evolution_path'],
               'prompts': destination_run['prompts'], 'release_sha256': destination.sha256,
               'target_recipe': target_recipe, 'metrics': {}, 'nodes': {'root': root_node}, 'complete': False}
    tree = expected_tree(destination, species, method)
    receipt = {'schema_version': 1, 'kind': 'verified-root-import', 'species': species, 'method': method,
        'source': {'recipe': str(source.recipe_path), 'recipe_file_sha256': file_sha256(source.recipe_path),
            'release_sha256': source.sha256, 'directory': str(source_directory),
            'manifest_sha256': source_hashes['manifest.json'], 'run_json_sha256': source_hashes['run.json'],
            'run': source_run, 'verified_nodes': verified['nodes'], 'verified_tiles': verified['tiles'],
            'metrics': deepcopy(manifest['metrics']), 'selected_root_tiles': manifest['nodes']['root']['selected_tiles'],
            'root_anchor_sha256': root_node['anchor_sha256'],
            'root_target_file_sha256': files[root_node['target']][1],
            'inputs': {key: {'path': source.data[key], 'sha256': source.data[key + '_sha256']}
                       for key in _source_keys(source.data)}, 'root_sidecar_sha256': donor_sidecars},
        'destination': {'recipe': str(destination.recipe_path), 'release_sha256': destination.sha256,
                        'directory': str(destination_directory), 'run': destination_run,
                        'root_anchor_sha256': root_node['anchor_sha256']},
        'equivalent_root_recipe': common_recipe,
        'permitted_differences': {'child_grid': {'source': source.config(method).child_grid,
                                               'destination': destination.config(method).child_grid},
                                  'release_sha256': True, 'output_paths': True},
        'imported_root_tiles': len(root_node['tiles']),
        'pending_descendant_tiles': sum(node['tiles'] for node_id, node in tree.items() if node_id != 'root'),
        'root_files': {relative: digest for relative, (_, digest) in files.items()},
        'target_cache': {'recipe': target_recipe, 'source_directory': str(source_output / '.target-cache'),
                         'destination_directory': str(cache_directory),
                         'failure_policy': 'retain validated immutable cache entries after failed run publication',
                         'files': {name: digest for name, (_, digest) in cache_files.items()}},
        'preservation': {'root_tile_png_pt': 'byte-identical', 'initial_root_assets': 'byte-identical',
            'anchor': 'logical tensor hash; normal generation may rewrite the torch archive bytes',
            'descendants': 'none copied; normal generation must sample all recipient descendants',
            'metrics': 'donor metrics retained only in this receipt; recipient generation metrics are empty'}}
    destination_output.mkdir(parents=True, exist_ok=True)
    # Cache entries may be adopted by another successfully published import.
    # They are immutable shared outputs: failures clean staging, never the cache.
    with tempfile.TemporaryDirectory(prefix='.root-import-', dir=destination_output) as temporary:
        temporary = Path(temporary)
        staged = temporary / species / method
        staged.mkdir(parents=True)
        for relative, (path, digest) in files.items():
            _copy_checked(path, staged / relative, digest)
        for relative, record in sidecars.items():
            atomic_json(staged / relative, record)
        atomic_json(staged / 'run.json', destination_run)
        atomic_json(staged / 'manifest.json', partial)
        receipt['destination'].update(run_json_sha256=file_sha256(staged / 'run.json'),
                                       imported_manifest_sha256=file_sha256(staged / 'manifest.json'))
        atomic_json(staged / 'root-reuse.json', receipt)
        for name, (path, digest) in cache_files.items():
            _copy_checked(path, temporary / '.target-cache' / name, digest)
        from scripts.verify_gallery import validate_run_identity
        validate_run_identity(staged, species, method, destination.catalog, destination.path('adapter'),
            destination.config(method), pyramids=destination.data.get('pyramids', True),
            prompt_plan=destination_run['prompts'], release_sha256=destination.sha256)
        _current(source)
        _current(destination)
        if any(file_sha256(source_directory / name) != digest for name, digest in source_hashes.items()):
            raise ValueError('Donor run/manifest changed while import was running')
        _run_directory(destination, species, method)
        try:
            cache_directory.mkdir()
        except FileExistsError:
            if not cache_directory.is_dir() or cache_directory.is_symlink():
                raise ValueError('Unsafe destination target cache directory')
        for name, (_, digest) in cache_files.items():
            target = _checked_path(destination.root, (cache_directory / name).relative_to(destination.root))
            try:
                os.link(temporary / '.target-cache' / name, target)
            except FileExistsError:
                if not target.is_file() or file_sha256(target) != digest:
                    raise ValueError(f'Destination target cache changed during import: {target}')
        destination_directory.parent.mkdir(parents=True, exist_ok=True)
        _run_directory(destination, species, method)
        _publish_directory(staged, destination_directory)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-recipe', type=Path, required=True)
    parser.add_argument('--destination-recipe', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT, help='Project containing both release recipes')
    parser.add_argument('--species')
    parser.add_argument('--method', choices=('bootstrap', 'guided'))
    args = parser.parse_args(argv)
    source = load_release(args.source_recipe, root=args.root)
    destination = load_release(args.destination_recipe, root=args.root)
    pairs = destination.pairs([args.species] if args.species else None, [args.method] if args.method else None)
    for species, method in pairs:
        if (species, method) not in source.pairs():
            raise ValueError(f'Donor does not declare recipient pair: {species}/{method}')
    for species, method in pairs:
        receipt = import_roots(source, destination, species, method)
        print(json.dumps({'species': species, 'method': method,
                          'imported_root_tiles': receipt['imported_root_tiles'],
                          'pending_descendant_tiles': receipt['pending_descendant_tiles'],
                          'receipt': str(destination.run_path(species, method) / 'root-reuse.json')}))


if __name__ == '__main__':
    main()
