"""Verify the Gen I PhotoQuilt paths and assemble an isolated Sites candidate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import file_sha256
from pokemon_mosaic.web_export import _json, _publish_report, _sha
from scripts.browser_check import generated_species
from scripts.pack_site_gallery import BLOCK_SIZE, CATALOG
from scripts.render_photoquilt_gen1 import LAUNCHER, check_plan, upstream_proof, verify_model
from scripts.repack_legacy_gen1 import LEGACY_METHODS
from scripts.stage_photoquilt_cycles import (
    COORDINATES, GRID, HOSTING, LIMIT, METHOD, PACKAGER, TILE_SIZE,
    load_manifest, read, verify_archive, verify_packed_node,
)

SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')
SHA256 = re.compile(r'[a-f0-9]{64}')
CELLS_PER_NODE = GRID ** 2
PACKS_PER_NODE = (GRID // BLOCK_SIZE) ** 2
EXPECTED_FAMILIES = 56
EXPECTED_NODES = 128
EXPECTED_SPECIES = 126


def files_under(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f'Expected an ordinary asset directory: {root}')
    files = set()
    for path in root.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f'Unexpected static asset: {path}')
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
    return files


def copy_files(source, output, relative_paths, *, digests=None):
    for relative in relative_paths:
        path = source / relative
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        if digests is not None and file_sha256(destination) != digests[relative]:
            raise ValueError(f'Verified asset changed while assembling the Site: {path}')


def verify_fixed_legacy_assets(original, overlay, receipt):
    expected_files = set()
    for row in receipt:
        path = Path(row['relative_path'])
        if path.is_absolute() or not path.parts or '..' in path.parts or path.as_posix() in expected_files:
            raise ValueError(f'Invalid fixed legacy asset path: {path}')
        expected_files.add(path.as_posix())
        left, right = original / path, overlay / path
        if (left.is_symlink() or right.is_symlink() or left.stat().st_size != row['bytes']
                or file_sha256(left) != row['sha256'] or file_sha256(right) != row['sha256']):
            raise ValueError(f'Fixed legacy asset changed: {path}')
    return expected_files


def verify_legacy(source, overlay, planned_catalog):
    original = source / 'dist/data'
    replacement = overlay / 'data'
    receipt = read(overlay / 'repack-receipt.json')
    repacked_catalog = read(overlay / CATALOG)
    detail_size = receipt['encoder'].get('tile_size', TILE_SIZE)
    if type(detail_size) is not int or detail_size not in (320, TILE_SIZE):
        raise ValueError('Unexpected legacy comparison tile size')
    if (receipt['source_catalog_sha256'] != file_sha256(source / 'dist' / CATALOG)
            or receipt['overlay_catalog_sha256'] != file_sha256(overlay / CATALOG)
            or not receipt['preserve_linked_tile_bytes']):
        raise ValueError('Legacy comparison overlay differs from the original Site catalog')
    before = {(entry['species'], entry['method']): entry for entry in planned_catalog['gallery']
              if entry['method'] in LEGACY_METHODS}
    after = {(entry['species'], entry['method']): entry for entry in repacked_catalog['gallery']
             if entry['method'] in LEGACY_METHODS}
    proofs = {(row['species'], row['method']): row for row in receipt['entries']}
    if not (len(before) == len(after) == len(proofs) == len(receipt['entries']) == 24
            and before.keys() == after.keys() == proofs.keys()):
        raise ValueError('Expected all 24 legacy Guided and Bootstrapped entries')
    copied = set()
    for (species, method), entry in after.items():
        folder = Path('gallery') / species / method
        previous = before[(species, method)]
        proof = proofs[(species, method)]
        if (not SLUG.fullmatch(species) or entry != {**previous, 'manifest_sha256': proof['display_manifest_sha256']}
                or proof['original_manifest_sha256'] != previous['manifest_sha256']
                or entry['manifest'] != (folder / 'manifest.bin').as_posix()):
            raise ValueError(f'Repacked comparison entry differs from the original: {species}/{method}')
        original_files = files_under(original / folder)
        packed_files = files_under(replacement / folder)
        fixed = verify_fixed_legacy_assets(original / folder, replacement / folder, proof['fixed_assets'])
        expected_fixed = {name for name in original_files if 'packs' not in Path(name).parts and name != 'manifest.bin'}
        if original_files != packed_files or fixed != expected_fixed:
            raise ValueError(f'Repacked comparison file coverage differs: {species}/{method}')
        previous_manifest = load_manifest(original, previous)
        packed_manifest = load_manifest(replacement, entry)
        for node_id, node in packed_manifest['nodes'].items():
            verify_packed_node(overlay, Path('data') / folder, node, ordinary_tile_size=detail_size)
            original_node = previous_manifest['nodes'][node_id]
            for tile, prior_tile in zip(node['tiles'], original_node['tiles'], strict=True):
                if prior_tile.get('child_id') and tile['image_sha256'] != prior_tile['image_sha256']:
                    raise ValueError(f'Linked comparison tile changed: {species}/{method}/{node_id}')
                tile['image_sha256'] = prior_tile['image_sha256']
        if packed_manifest != previous_manifest:
            raise ValueError(f'Repacked comparison changes more than tile encoding: {species}/{method}')
        copied.update((Path('data') / folder / relative).as_posix() for relative in packed_files)
    if files_under(replacement) != {Path(path).relative_to('data').as_posix() for path in copied} | {'catalog.json'}:
        raise ValueError('Unexpected files in the legacy comparison overlay')
    return list(after.values()), copied, receipt


def node_tiles(node):
    tiles = {(tile['row'], tile['col']): tile for tile in node['tiles']}
    if len(node['tiles']) != CELLS_PER_NODE or tiles.keys() != COORDINATES:
        raise ValueError(f'Incomplete PhotoQuilt tile grid: {node["id"]}')
    return tiles


def verify_family(pack, family, line, target, checkpoint, plan_hash, launcher_hash):
    receipt = read(pack / 'receipt.json')
    entry = receipt['entry']
    folder = Path('gallery') / family / METHOD
    manifest_path = (folder / 'manifest.bin').as_posix()
    review_digests = receipt['reviews']
    native_digests = receipt['native_records']
    if (not SLUG.fullmatch(family) or receipt['family'] != family or receipt['line'] != line
            or receipt['model_sha256'] != checkpoint['sha256'] or receipt['plan_sha256'] != plan_hash
            or receipt['tiles'] != len(line) * CELLS_PER_NODE or receipt['nodes'].keys() != set(line)
            or len(review_digests) != len(line) or len(native_digests) != len(line)
            or not all(SHA256.fullmatch(digest) for digest in [*review_digests, *native_digests])
            or (entry['species'], entry['method'], entry['manifest'], entry['manifest_encoding'], entry['tile_pack_size'])
            != (family, METHOD, manifest_path, 'gzip', BLOCK_SIZE)
            or entry['preview'] != (folder / 'nodes/root/preview.avif').as_posix()):
        raise ValueError(f'Invalid completed PhotoQuilt receipt: {family}')
    manifest = load_manifest(pack / 'data', entry)
    provenance = manifest['provenance']
    root_id = manifest['root_id']
    if ((manifest['schema_version'], manifest['species'], manifest['method'], manifest['complete'], root_id)
            != (1, family, METHOD, True, 'root') or manifest['run_hash'] != _sha(_json(provenance))
            or len(manifest['nodes']) != len(line)
            or set(manifest['nodes']) != set(receipt['nodes'].values())
            or provenance['implementation'] != 'https://github.com/KooroshRH/PhotoQuilt'
            or provenance['source_target_sha256'] != target['sha256']
            or provenance['repeat_review_sha256'] != review_digests[-1]):
        raise ValueError(f'Invalid verified PhotoQuilt manifest: {family}')
    files = {(Path('data') / manifest_path).as_posix()}
    previous_node, previous_run, previous_tiles = None, None, None
    for depth, name in enumerate(reversed(line)):
        node_id = receipt['nodes'][name]
        node = manifest['nodes'][node_id]
        tile_species = line[len(line) - depth - 2]
        tiles = node_tiles(node)
        if (not SLUG.fullmatch(node_id) or (node['id'], node['species'], node['tile_species'])
                != (node_id, name, tile_species) or (node['grid'], node['width'], node['height'])
                != (GRID, GRID * TILE_SIZE, GRID * TILE_SIZE)):
            raise ValueError(f'PhotoQuilt native geometry or species mismatch: {family}/{node_id}')
        run_path = pack / 'native-records' / f'{depth}.json'
        run_bytes = run_path.read_bytes()
        run = read(run_path)
        binding = provenance if depth == 0 else provenance['children'][node_id]
        if (_sha(run_bytes) != native_digests[depth] or not upstream_proof(run, checkpoint, plan_hash, launcher_hash)
                or run['gen1_line'] != line or (run['species'], run['tile_species']) != (name, tile_species)
                or binding['native_tile_size'] != TILE_SIZE or binding['display_tile_quality'] != receipt['display_quality']
                or (binding['source_run_sha256'], binding['source_mosaic_sha256'], binding['source_target_sha256'])
                != (native_digests[depth], run['mosaic_sha256'], run['target_sha256'])
                or binding['adapter'] != {'kind': checkpoint['kind'], 'cumulative_steps': checkpoint['cumulative_steps'],
                                          'sha256': checkpoint['sha256']}):
            raise ValueError(f'PhotoQuilt native run or checkpoint proof mismatch: {family}/{node_id}')
        if depth == 0:
            if (node_id, node['parent_id'], node['parent_tile'], run['target_sha256']) != ('root', None, None, target['sha256']):
                raise ValueError(f'Unexpected outer PhotoQuilt target or ancestry: {family}')
        else:
            selected = tuple(node['parent_tile'])
            row, col = selected
            if (selected not in COORDINATES or node['parent_id'] != previous_node['id']
                    or node_id != f'{previous_node["id"]}-{row}-{col}' or run['parent_tile'] != list(selected)
                    or run['parent_species'] != previous_node['species']
                    or run['parent_mosaic_sha256'] != previous_run['mosaic_sha256']
                    or [tile['child_id'] for tile in previous_tiles.values() if tile['child_id']] != [node_id]
                    or previous_tiles[selected]['child_id'] != node_id):
                raise ValueError(f'PhotoQuilt child does not bind its parent crop: {family}/{node_id}')
            if depth == len(line) - 1 and (
                    run['parent_review_sha256'] != review_digests[depth - 1]
                    or run['parent_run_sha256'] != native_digests[depth - 1]
                    or run['parent_tile_rgb_sha256'] != previous_tiles[selected]['source_pixels_sha256']):
                raise ValueError(f'PhotoQuilt base does not bind its verified sample crop: {family}')
        for kind in ('preview', 'target'):
            relative = f'nodes/{node_id}/{kind}.avif'
            under_data = (Path('data') / folder / relative).as_posix()
            if node[kind] != relative or file_sha256(pack / under_data) != node[f'{kind}_sha256']:
                raise ValueError(f'PhotoQuilt {kind} hash mismatch: {family}/{node_id}')
            files.add(under_data)
        verify_packed_node(pack, Path('data') / folder, node)
        files.update((Path('data') / folder / 'nodes' / node_id / 'packs' / f'{row}_{col}.bin').as_posix()
                     for row, col in COORDINATES if row < GRID // BLOCK_SIZE and col < GRID // BLOCK_SIZE)
        previous_node, previous_run, previous_tiles = node, run, tiles
    repeat = manifest['repeat']
    coordinate = tuple(repeat['tile'])
    if (repeat['from_node'] != previous_node['id'] or repeat['to_node'] != root_id
            or coordinate not in COORDINATES or any(tile['child_id'] for tile in previous_tiles.values())):
        raise ValueError(f'PhotoQuilt base repeat does not reopen its terminal stage: {family}')
    pack_proof = {'tile_packs': len(line) * PACKS_PER_NODE, 'manifest_sha256': entry['manifest_sha256'],
                  'packed_asset_bytes': sum((pack / path).stat().st_size for path in files)}
    if (receipt['packs'] != pack_proof or receipt['files'].keys() != files
            or {f'data/{path}' for path in files_under(pack / 'data')} != files
            or files_under(pack / 'native-records') != {f'{depth}.json' for depth in range(len(line))}
            or any(file_sha256(pack / path) != digest for path, digest in receipt['files'].items())):
        raise ValueError(f'PhotoQuilt packed file SHA-256 or inventory mismatch: {family}')
    return receipt, files


def merge_catalog(catalog, comparisons, photoquilt):
    views = {name: {method: view for method, view in methods.items() if method in LEGACY_METHODS}
             for name, methods in catalog['generated_views'].items()}
    direct_views = {}
    for family, receipt in photoquilt.items():
        for name, node_id in receipt['nodes'].items():
            if name == family:
                continue
            if name in direct_views and name != 'eevee':
                raise ValueError(f'Unexpected shared PhotoQuilt species: {name}')
            if name != 'eevee' or family == 'vaporeon':
                direct_views[name] = {'root_species': family, 'node_id': node_id}
    eligible = {row['name'] for row in catalog['species'] if row['eligible']}
    if (photoquilt.keys() | direct_views.keys() != eligible
            or any(methods and name not in eligible for name, methods in views.items())):
        raise ValueError('Generated views must match the eligible Gen I species')
    for name, view in direct_views.items():
        views.setdefault(name, {})[METHOD] = view
    return {**catalog, 'gallery': [*comparisons, *(row['entry'] for row in photoquilt.values())],
            'generated_views': {name: methods for name, methods in views.items() if methods}}


def copy_shell(source, project, catalog):
    dist = source / 'dist'
    assets = {name for name in files_under(dist) if not name.startswith('data/')}
    if not {'index.html', 'app.js', 'styles.css', 'viewer.js'} <= assets:
        raise ValueError('Expected the complete Pokédex frontend')
    copy_files(dist, project / 'dist', assets)
    copy_files(source, project, {'package.json', str(HOSTING)})
    copy_files(source / 'tests', project / 'tests', files_under(source / 'tests'))
    profiles_file = Path('data/dex/profiles.json')
    profiles = read(dist / profiles_file)
    gen1_ids = {str(row['id']) for row in catalog['species']}
    profiles = {number: row for number, row in profiles.items() if number in gen1_ids}
    if profiles.keys() != gen1_ids:
        raise ValueError('The Pokédex profile data must cover all 151 Gen I entries')
    dex_assets = set()
    for number, profile in profiles.items():
        if art := profile.get('art'):
            if art != f'art/{number}.webp':
                raise ValueError(f'Unexpected Gen I portrait path: {art}')
            dex_assets.add(Path('data/dex') / art)
    for name, methods in catalog['generated_views'].items():
        for method, view in methods.items():
            if sample := view.get('sample'):
                if method not in LEGACY_METHODS or sample != f'dex/samples/{method}/{name}.avif':
                    raise ValueError(f'Unexpected legacy display sample: {sample}')
                dex_assets.add(Path('data') / sample)
    if (dist / 'data/.generated-gallery').is_file():
        dex_assets.add(Path('data/.generated-gallery'))
    copy_files(dist, project / 'dist', dex_assets)
    saved = project / 'dist' / profiles_file
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_bytes(_json(profiles))


def candidate(source, plan_path, model, packs, legacy_overlay, output, archive, report, *, packager=PACKAGER):
    destinations = {output, archive, report}
    input_folders = (source, plan_path.parent, model, packs, legacy_overlay)
    if (len(destinations) != 3 or any(path.exists() for path in destinations)
            or any(path.is_relative_to(folder) or folder.is_relative_to(path) for path in destinations for folder in input_folders)
            or archive.is_relative_to(output) or report.is_relative_to(output)):
        raise ValueError('Choose new independent destinations outside the source inputs')
    if read(source / HOSTING).get('static') != {'directory': 'dist'}:
        raise ValueError('Expected the existing static Pokédex Site project')
    plan, _ = check_plan(plan_path)
    _, checkpoint = verify_model(model, plan)
    plan_hash, launcher_hash = file_sha256(plan_path), file_sha256(LAUNCHER)
    planned_catalog = read(Path(plan['catalog']))
    paths = plan['paths']
    if {path.name for path in packs.iterdir()} != paths.keys():
        raise ValueError('Packed PhotoQuilt output must contain all 56 completed paths')
    comparisons, comparison_files, legacy = verify_legacy(source, legacy_overlay, planned_catalog)
    verified = {}
    for family, line in paths.items():
        verified[family] = verify_family(packs / family, family, line, plan['targets'][family], checkpoint,
                                         plan_hash, launcher_hash)
    receipts = {name: receipt for name, (receipt, _) in verified.items()}
    tiles = sum(receipt['tiles'] for receipt in receipts.values())
    nodes = sum(len(receipt['nodes']) for receipt in receipts.values())
    catalog = merge_catalog(planned_catalog, comparisons, receipts)
    active = len(generated_species(catalog))
    inactive = len(catalog['species']) - active
    if (len(receipts), nodes, tiles, active, inactive) != (
            EXPECTED_FAMILIES, EXPECTED_NODES, EXPECTED_NODES * CELLS_PER_NODE, EXPECTED_SPECIES, 25):
        raise ValueError('The Site candidate lacks the requested Gen I render or Pokédex coverage')
    catalog['release_name'] = plan['profile']
    catalog['release_sha256'] = _sha(_json({'plan': plan_hash, 'model': checkpoint['sha256'],
                                           'gallery': catalog['gallery']}))
    for path in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)
    with (TemporaryDirectory(dir=output.parent, prefix='.gen1-site-') as temporary,
          TemporaryDirectory(dir=archive.parent, prefix='.gen1-archive-') as archive_tmp):
        project = Path(temporary) / 'project'
        dist = project / 'dist'
        copy_shell(source, project, catalog)
        copy_files(legacy_overlay, dist, comparison_files)
        for family, (receipt, files) in verified.items():
            copy_files(packs / family, dist, files, digests=receipt['files'])
        (dist / CATALOG).write_bytes(_json(catalog))
        staged_archive = Path(archive_tmp) / 'site.tar.gz'
        subprocess.run(['node', str(packager), str(project), str(staged_archive)], check=True,
                       stdout=subprocess.PIPE, env={**os.environ, 'TMPDIR': str(output.parent)})
        measurements = verify_archive(project, staged_archive)
        result = {
            'candidate': str(output), 'archive': {**measurements, 'path': str(archive)},
            'catalog_sha256': file_sha256(dist / CATALOG), 'release_sha256': catalog['release_sha256'],
            'model_sha256': checkpoint['sha256'], 'plan_sha256': plan_hash,
            'photoquilt_lines': len(receipts), 'legacy_entries': len(comparisons), 'native_mosaics': nodes,
            'native_tiles': tiles, 'repeat_links': len(receipts), 'generated_species': active,
            'inactive_species': inactive, 'tile_packs': sum(row['packs']['tile_packs'] for row in receipts.values()),
            'legacy_quality': legacy['encoder']['quality'],
            'legacy_tile_size': legacy['encoder'].get('tile_size', TILE_SIZE),
            'photoquilt_qualities': sorted({row['display_quality'] for row in receipts.values()}),
            'manifest_sha256': {name: row['entry']['manifest_sha256'] for name, row in receipts.items()},
        }
        if not measurements['within_budget']:
            _publish_report(report, _json(result))
            raise ValueError(f'Gen I Site archive exceeds {LIMIT} bytes: {measurements["expanded_bytes"]} expanded bytes')
        project.rename(output)
        staged_archive.rename(archive)
    _publish_report(report, _json(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=ROOT / 'web', type=Path)
    parser.add_argument('--plan', default=ROOT / 'runs/photoquilt-gen1/release-input/plan.json', type=Path)
    for name in ('model', 'packs', 'legacy-overlay', 'output', 'archive', 'report'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--packager', default=PACKAGER, type=Path)
    args = parser.parse_args()
    try:
        result = candidate(*(getattr(args, name).resolve() for name in (
            'source', 'plan', 'model', 'packs', 'legacy_overlay', 'output', 'archive', 'report',
        )), packager=args.packager.resolve())
        print(_json(result).decode())
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
