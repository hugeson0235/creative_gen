"""Stage official PhotoQuilt PNGs as display assets for the gallery.

Each --run JSON supplies species, tile_species, mosaic, target, tile_size,
upstream_commit and command. PNG paths are relative to that JSON when they are
not absolute. The target is the generated base image supplied to PhotoQuilt.
Optional --child JSON records also specify parent_species and parent_tile as
[row, col]. Their targets must be exact RGB crops of their parent mosaic.
A third-stage record also binds its root species, parent node and sample review.
An optional --repeat-review binds a selected native tile of the third stage
back to the canonical root.

The new output is a static data overlay. It contains only the new method's
assets and a catalog including the existing entries. Place it over a copy of
the existing site data to serve all methods together. Use --replace to update
matching PhotoQuilt rows in the overlay catalog.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pokemon_mosaic.web_export import OPTIONS, _absolute, _json, _publish_directory

MODEL_REPOSITORY = re.compile(r'[a-zA-Z0-9][\w.-]*/[a-zA-Z0-9][\w.-]*', re.ASCII)
MODEL_REVISION = re.compile(r'[0-9a-f]{40}')


def read_png(path, expected_sha256):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f'Source PNG does not match its run record: {path}')
        stream.seek(0)
        with Image.open(stream) as source:
            if source.format != 'PNG':
                raise ValueError(f'Expected a PNG source: {path}')
            return source.convert('RGB'), digest


def encode_avif(path, image, quality, *, speed=6):
    with path.open('xb') as stream:
        image.save(stream, format='AVIF', quality=quality, speed=speed, **OPTIONS)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        with Image.open(stream) as decoded:
            if decoded.format != 'AVIF' or decoded.size != image.size:
                raise ValueError(f'Encoded display asset has the wrong format or dimensions: {path}')
            decoded.load()
    return digest


def read_run(run_path, catalog_species):
    run_raw = run_path.read_bytes()
    run = json.loads(run_raw)
    if not isinstance(run, dict):
        raise ValueError(f'Expected an object in the run record: {run_path}')
    species, tile_species = run.get('species'), run.get('tile_species')
    if not isinstance(species, str) or not re.fullmatch(r'[a-z0-9-]+', species):
        raise ValueError(f'Invalid species in run record: {run_path}')
    if 'root_species' in run:
        root, parent, node_id = (run.get(key) for key in ('root_species', 'parent_species', 'parent_node_id'))
        if not isinstance(root, str) or not isinstance(parent, str):
            raise ValueError('A base mosaic must name its final and parent species')
        length = run.get('cycle_length', 3)
        if length == 2:
            valid_path = (parent == root and node_id == 'root'
                          and catalog_species.get(root, {}).get('predecessor') == species)
        else:
            valid_path = (length == 3 and catalog_species.get(root, {}).get('predecessor') == parent
                          and catalog_species.get(parent, {}).get('predecessor') == species
                          and isinstance(node_id, str) and re.fullmatch(r'root-\d+-\d+', node_id))
        if (
            tile_species != root or not valid_path
            or species not in catalog_species or catalog_species[species].get('predecessor') is not None
        ):
            raise ValueError('A base mosaic must use the final species of its evolution line')
        for key in ('parent_run_sha256', 'parent_mosaic_sha256', 'parent_review_sha256', 'parent_tile_rgb_sha256'):
            if not isinstance(run.get(key), str) or not re.fullmatch(r'[0-9a-f]{64}', run[key]):
                raise ValueError(f'A base mosaic requires a valid {key} digest')
    elif not tile_species or catalog_species.get(species, {}).get('predecessor') != tile_species:
        raise ValueError(f'PhotoQuilt tile species must be the catalog predecessor of {species}')
    commit, command, tile_size = run.get('upstream_commit'), run.get('command'), run.get('tile_size')
    if (not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit)
            or not isinstance(command, list) or not command
            or any(not isinstance(arg, str) for arg in command)):
        raise ValueError(f'Run record must contain the upstream commit and executed command: {run_path}')
    if type(tile_size) is not int or tile_size != 512:
        raise ValueError('Expected the official SD 2.1 tile size of 512 pixels')
    parameters = run.get('parameters', {})
    if not isinstance(parameters, dict) or parameters.get('tile_overlap', 0) != 0:
        raise ValueError('Display tile crops require the non-overlapping PhotoQuilt setting')
    adapter = run.get('adapter')
    if adapter is not None and (
        not isinstance(adapter, dict)
        or not isinstance(adapter.get('sha256'), str)
        or not re.fullmatch(r'[0-9a-f]{64}', adapter['sha256'])
    ):
        raise ValueError(f'Adapter provenance requires a SHA-256 digest: {run_path}')
    if adapter and adapter.get('kind') == 'full_unet_checkpoint' and (
        type(adapter.get('cumulative_steps')) is not int or adapter['cumulative_steps'] <= 0
    ):
        raise ValueError(f'A full UNet checkpoint requires its completed update count: {run_path}')
    reference = run.get('reference_pipeline')
    if reference is not None and (
        not isinstance(reference, dict)
        or not isinstance(reference.get('model'), str)
        or not MODEL_REPOSITORY.fullmatch(reference['model'])
        or not isinstance(reference.get('revision'), str)
        or not MODEL_REVISION.fullmatch(reference['revision'])
    ):
        raise ValueError(f'Reference pipeline provenance requires a repository and revision: {run_path}')
    sources = {}
    for kind in ('mosaic', 'target'):
        path = run.get(kind)
        if not isinstance(path, str) or not path:
            raise ValueError(f'Missing {kind} PNG path in run record: {run_path}')
        sources[kind] = _absolute(run_path.parent / path)

    return run, sources, hashlib.sha256(run_raw).hexdigest()


def stage_node(record, method, node_id, *, tile_quality, tile_speed, parent_id=None, parent_tile=None,
               link_tiles=()):
    run, sources, record_sha256 = record
    tile_size = run['tile_size']
    mosaic, mosaic_sha256 = read_png(sources['mosaic'], run.get('mosaic_sha256'))
    target, target_sha256 = read_png(sources['target'], run.get('target_sha256'))
    if parent_tile is not None:
        target_pixels = hashlib.sha256(target.tobytes()).hexdigest()
        if target.size != (tile_size, tile_size) or target_pixels != parent_tile['source_pixels_sha256']:
            raise ValueError(f'Child target pixels differ from the official parent tile: {sources["target"]}')
    width, height = mosaic.size
    if width != height or width % tile_size or width < tile_size:
        raise ValueError(f'PhotoQuilt output must contain a complete square grid of {tile_size}px tiles')
    parameters = run.get('parameters', {})
    if parameters.get('width', width) != width or parameters.get('height', height) != height:
        raise ValueError('PhotoQuilt output dimensions differ from the recorded command')

    grid = width // tile_size
    node_path = f'nodes/{node_id}'
    directory = method / node_path
    (directory / 'tiles').mkdir(parents=True)
    preview_sha256 = encode_avif(directory / 'preview.avif', mosaic.resize((1024, 1024), Image.Resampling.LANCZOS), 50)
    target_display_sha256 = encode_avif(directory / 'target.avif', target, 60)

    def encode_tile(job):
        row, col, tile = job
        image = f'{node_path}/tiles/{row}_{col}.avif'
        quality = max(tile_quality, 20) if (row, col) in link_tiles else tile_quality
        return {'row': row, 'col': col, 'image': image, 'child_id': None,
                'source_pixels_sha256': hashlib.sha256(tile.tobytes()).hexdigest(),
                'image_sha256': encode_avif(method / image, tile, quality, speed=tile_speed)}

    tiles = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in range(grid):
            y = row * tile_size
            jobs = []
            for col in range(grid):
                x = col * tile_size
                jobs.append((row, col, mosaic.crop((x, y, x + tile_size, y + tile_size))))
            tiles.extend(pool.map(encode_tile, jobs))

    node = {'id': node_id, 'species': run['species'], 'tile_species': run['tile_species'],
            'parent_id': parent_id,
            'parent_tile': run['parent_tile'] if parent_tile else None,
            'grid': grid, 'width': width, 'height': height,
            'preview': f'{node_path}/preview.avif', 'target': f'{node_path}/target.avif', 'tiles': tiles,
            'preview_sha256': preview_sha256, 'target_sha256': target_display_sha256}
    provenance = {'upstream_commit': run['upstream_commit'], 'source_run_sha256': record_sha256,
                  'source_mosaic_sha256': mosaic_sha256, 'source_target_sha256': target_sha256,
                  'native_tile_size': tile_size, 'display_tile_quality': tile_quality,
                  'display_tile_speed': tile_speed}
    numeric_parameters = ('steps', 'noise_steps', 'guidance_scale', 'tile_batch',
                          'bootstrap_size', 'tile_overlap', 'seed')
    public_parameters = {key: parameters[key] for key in numeric_parameters
                         if type(parameters.get(key)) in (int, float)}
    model, revision, dtype = (parameters.get(key) for key in ('model', 'model_revision', 'dtype'))
    if isinstance(model, str) and MODEL_REPOSITORY.fullmatch(model):
        public_parameters['model'] = model
    if isinstance(revision, str) and MODEL_REVISION.fullmatch(revision):
        public_parameters['model_revision'] = revision
    if dtype in ('float16', 'bfloat16', 'float32'):
        public_parameters['dtype'] = dtype
    provenance['parameters'] = public_parameters
    if run.get('adapter') is not None:
        provenance['adapter'] = {'sha256': run['adapter']['sha256']}
        if run['adapter'].get('kind') == 'full_unet_checkpoint':
            provenance['adapter'].update(kind='full_unet_checkpoint',
                                         cumulative_steps=run['adapter']['cumulative_steps'])
    if link_tiles:
        provenance['display_link_tile_quality'] = max(tile_quality, 20)
    if 'root_species' in run:
        for key in ('parent_run_sha256', 'parent_mosaic_sha256', 'parent_review_sha256', 'parent_tile_rgb_sha256'):
            provenance[key] = run[key]
    if run.get('reference_pipeline') is not None:
        provenance['reference_pipeline'] = {
            key: run['reference_pipeline'][key] for key in ('model', 'revision')
        }
    return node, provenance


def review_coordinates(review, stage):
    coord = review.get(f'{stage}_tile')
    if (not isinstance(coord, list) or len(coord) != 2
            or any(type(value) is not int or value < 0 for value in coord)):
        raise ValueError(f'Invalid reviewed {stage} tile coordinate')
    return tuple(coord)


def reviewed_crop(path, review, stage, run, provenance):
    if (
        (review.get('species'), review.get('tile_species'), review.get('adapter_sha256'))
        != (run['species'], run['tile_species'], provenance.get('adapter', {}).get('sha256'))
        or (review.get('run_sha256'), review.get('mosaic_sha256'))
        != (provenance['source_run_sha256'], provenance['source_mosaic_sha256'])
        or review.get('target_sha256', provenance['source_target_sha256']) != provenance['source_target_sha256']
    ):
        raise ValueError(f'The {stage} review identifies a different native render: {path}')
    crop = review.get(f'{stage}_crop')
    digest = review.get(f'{stage}_crop_sha256')
    if not isinstance(crop, str) or not isinstance(digest, str):
        raise ValueError(f'Missing reviewed {stage} crop or digest: {path}')
    native, _ = read_png(path.parent / crop, digest)
    pixels = hashlib.sha256(native.tobytes()).hexdigest()
    if native.size != (512, 512) or pixels != review.get(f'{stage}_crop_rgb_sha256'):
        raise ValueError(f'The reviewed {stage} crop differs from its 512px RGB record: {path}')
    return review_coordinates(review, stage), pixels


def stage_run(record, children, data, *, tile_quality, tile_speed, repeat_review=None):
    run = record[0]
    species = run['species']
    method_path = f'gallery/{species}/photoquilt'
    method = data / method_path
    links = {}
    if repeat_review is not None:
        bases = [child for child, *_ in children if 'root_species' in child]
        if len(bases) != 1 or len(children) != bases[0].get('cycle_length', 3) - 1:
            raise ValueError(f'A repeat for {species} requires all native stages of its path')
        for child, *_ in children:
            parent_id = child.get('parent_node_id', 'root')
            links[parent_id] = (tuple(child['parent_tile']),)
        base = bases[0]
        origin = '-'.join([base['parent_node_id'], *map(str, base['parent_tile'])])
        links[origin] = (review_coordinates(repeat_review[1], 'repeat'),)
    root, root_provenance = stage_node(
        record, method, 'root', tile_quality=tile_quality, tile_speed=tile_speed,
        link_tiles=links.get('root', ()),
    )
    nodes, sources = {'root': root}, {'root': root_provenance}
    # First-level links must exist before their base-stage children are bound.
    for child_record in sorted(children, key=lambda item: 'parent_node_id' in item[0]):
        child = child_record[0]
        parent_id = child.get('parent_node_id', 'root')
        parent_node = nodes.get(parent_id)
        if not parent_node or child['parent_species'] != parent_node['species'] or child['species'] != parent_node['tile_species']:
            raise ValueError(f'Child source species differs from the local species of {species}')
        parent_provenance = sources[parent_id]
        parent_mosaic_sha256 = parent_provenance['source_mosaic_sha256']
        if child.get('parent_mosaic_sha256', parent_mosaic_sha256) != parent_mosaic_sha256:
            raise ValueError(f'Child run identifies a different {species} parent mosaic')
        row, col = child['parent_tile']
        grid = parent_node['grid']
        if not (0 <= row < grid and 0 <= col < grid):
            raise ValueError(f'PhotoQuilt parent tile is outside the {species} grid')
        parent = parent_node['tiles'][row * grid + col]
        if 'root_species' in child:
            if child['parent_run_sha256'] != parent_provenance['source_run_sha256']:
                raise ValueError(f'Base mosaic identifies a different parent run for {species}')
            if child['parent_tile_rgb_sha256'] != parent['source_pixels_sha256']:
                raise ValueError(f'Base mosaic identifies different parent tile pixels for {species}')
            adapter = parent_provenance.get('adapter')
            if not adapter or adapter != root_provenance.get('adapter') or child.get('adapter', {}).get('sha256') != adapter['sha256']:
                raise ValueError(f'Base mosaic uses a different adapter for {species}')
        node_id = f'{parent_id}-{row}-{col}'
        if node_id in nodes:
            raise ValueError(f'Multiple PhotoQuilt children link to {species} tile {row}, {col}')
        nodes[node_id], sources[node_id] = stage_node(
            child_record, method, node_id, tile_quality=tile_quality,
            tile_speed=tile_speed, parent_id=parent_id, parent_tile=parent, link_tiles=links.get(node_id, ()),
        )
        parent['child_id'] = node_id
    provenance = {'implementation': 'https://github.com/KooroshRH/PhotoQuilt', **root_provenance,
                  'children': {node_id: binding for node_id, binding in sources.items() if node_id != 'root'}}
    manifest = {'schema_version': 1, 'species': species, 'method': 'photoquilt',
                'root_id': 'root', 'complete': True, 'nodes': nodes, 'run_hash': None,
                'provenance': provenance}
    if repeat_review is not None:
        path, review, digest = repeat_review
        (row, col), pixels = reviewed_crop(path, review, 'repeat', base, sources[origin])
        node = nodes[origin]
        grid = node['grid']
        if not (row < grid and col < grid):
            raise ValueError(f'Reviewed repeat falls outside the {species} base grid')
        tile = node['tiles'][row * grid + col]
        if tile['child_id'] is not None or pixels != tile['source_pixels_sha256']:
            raise ValueError(f'The reviewed repeat crop differs from the {species} base tile')
        manifest['repeat'] = {'from_node': origin, 'tile': [row, col], 'to_node': 'root'}
        provenance['repeat_review_sha256'] = digest
    manifest['run_hash'] = hashlib.sha256(_json(provenance)).hexdigest()
    manifest_raw = _json(manifest)
    (method / 'manifest.json').write_bytes(manifest_raw)
    return {'species': species, 'method': 'photoquilt',
            'manifest': f'{method_path}/manifest.json', 'preview': f'{method_path}/{root["preview"]}',
            'manifest_sha256': hashlib.sha256(manifest_raw).hexdigest()}, sum(len(node['tiles']) for node in nodes.values())


def export_photoquilt(catalog_path, run_paths, output, *, child_paths=(), repeat_paths=(), replace=False,
                     tile_quality=30, tile_speed=6):
    """Create a candidate overlay while leaving the input catalog untouched."""
    output = _absolute(output)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if type(tile_quality) is not int or not 1 <= tile_quality <= 100:
        raise ValueError('AVIF tile quality must be an integer from 1 to 100')
    if type(tile_speed) is not int or not 0 <= tile_speed <= 10:
        raise ValueError('AVIF tile speed must be an integer from 0 to 10')
    catalog = json.loads(_absolute(catalog_path).read_bytes())
    if catalog.get('schema_version') != 1 or not isinstance(catalog.get('gallery'), list):
        raise ValueError('Expected a version 1 gallery catalog')
    catalog_species = {entry['name']: entry for entry in catalog['species']}
    gallery = catalog['gallery']
    indices = {(entry['species'], entry['method']): index for index, entry in enumerate(gallery)}
    if len(indices) != len(gallery):
        raise ValueError('Gallery catalog has duplicate species and method pairs')
    runs = [read_run(_absolute(path), catalog_species) for path in run_paths]
    if not runs:
        raise ValueError('At least one completed PhotoQuilt run is required')
    children = {}
    for run, *_ in runs:
        species = run['species']
        if 'parent_species' in run or 'parent_tile' in run:
            raise ValueError(f'Pass the nested run for {species} with --child')
        if species in children or ((species, 'photoquilt') in indices and not replace):
            raise ValueError(f'A PhotoQuilt catalog entry already exists for {species}')
        children[species] = []
    for path in child_paths:
        child = read_run(_absolute(path), catalog_species)
        root_species = child[0].get('root_species', child[0].get('parent_species'))
        coord = child[0].get('parent_tile')
        if (not isinstance(root_species, str) or root_species not in children
                or not isinstance(coord, list) or len(coord) != 2
                or any(type(value) is not int for value in coord)):
            raise ValueError('A nested run must name a staged root and its integer [row, col] tile')
        children[root_species].append(child)
    repeats = {}
    for filename in repeat_paths:
        path = _absolute(filename)
        raw = path.read_bytes()
        review = json.loads(raw)
        family = review.get('tile_species') if isinstance(review, dict) else None
        if not isinstance(family, str) or family not in children or family in repeats:
            raise ValueError(f'A repeat review must identify one distinct staged root: {path}')
        repeats[family] = path, review, hashlib.sha256(raw).hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    tile_count = 0
    with tempfile.TemporaryDirectory(prefix='.photoquilt-export-', dir=output.parent) as temporary:
        data = Path(temporary) / 'data'
        for run in runs:
            family = run[0]['species']
            entry, tiles = stage_run(run, children[family], data, tile_quality=tile_quality,
                                     tile_speed=tile_speed, repeat_review=repeats.get(family))
            index = indices.get((entry['species'], entry['method']))
            if index is None:
                gallery.append(entry)
            else:
                gallery[index] = entry
            tile_count += tiles
        (data / 'catalog.json').write_bytes(_json(catalog))
        total_bytes = sum(path.stat().st_size for path in data.rglob('*') if path.is_file())
        _publish_directory(data, output)
    return {'output': str(output), 'runs': len(runs), 'children': sum(len(items) for items in children.values()),
            'tiles': tile_count, 'bytes': total_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', required=True, type=Path, help='Existing gallery catalog.json')
    parser.add_argument('--run', required=True, action='append', type=Path, help='Completed PhotoQuilt run JSON. Repeat for more families.')
    parser.add_argument('--child', action='append', type=Path, default=[], help='Completed nested PhotoQuilt run JSON with parent link')
    parser.add_argument('--repeat-review', action='append', type=Path, default=[], help='Reviewed native tile linking a base mosaic to its canonical root')
    parser.add_argument('--output', required=True, type=Path, help='New overlay candidate directory')
    parser.add_argument('--replace', action='store_true', help='Replace matching PhotoQuilt rows in the new overlay catalog')
    parser.add_argument('--tile-quality', type=int, default=30, help='AVIF quality for native-size display tiles (default: 30)')
    parser.add_argument('--tile-speed', type=int, default=6, help='AVIF encoding speed from 0 to 10 (default: 6)')
    args = parser.parse_args()
    try:
        print(json.dumps(export_photoquilt(args.catalog, args.run, args.output,
                                          child_paths=args.child, repeat_paths=args.repeat_review, replace=args.replace,
                                          tile_quality=args.tile_quality, tile_speed=args.tile_speed)))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
