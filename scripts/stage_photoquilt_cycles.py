"""Encode reviewed PhotoQuilt cycles and assemble a separate static Site candidate."""

from __future__ import annotations

import argparse
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import file_sha256
from pokemon_mosaic.web_export import _json, _publish_directory, _publish_report, _sha
from scripts.export_photoquilt import export_photoquilt, reviewed_crop
from scripts.pack_site_gallery import BLOCK_SIZE, CATALOG, TILE_COUNT, pack_manifest

METHOD = 'photoquilt'
HOSTING = Path('.openai/hosting.json')
PACKAGER = Path('/root/.codex/plugins/cache/openai-curated-remote/sites/1.1.7/scripts/package-site.mjs')
LIMIT = 256 * 1024 * 1024
GRID = 16
TILE_SIZE = 512
COORDINATES = {(row, col) for row in range(GRID) for col in range(GRID)}
STAGE_FIELDS = ('completed_roots', 'completed_children', 'completed_grandchildren')
REVIEW_STAGES = ('parent', 'sample', 'repeat')


def read(path):
    return json.loads(path.read_bytes())


def current_gallery(source):
    catalog = read(source / 'dist' / CATALOG)
    photoquilt = [row for row in catalog['gallery'] if row['method'] == METHOD]
    entries = {row['species']: row for row in photoquilt}
    lines = {row['name']: tuple(row['evolution_chain']) for row in catalog['species'] if row['name'] in entries}
    if (catalog['schema_version'] != 1 or not entries or len(entries) != len(photoquilt)
            or entries.keys() != lines.keys()
            or any(len(line) != 3 or line[-1] != family for family, line in lines.items())
            or len({name for line in lines.values() for name in line}) != 3 * len(lines)):
        raise ValueError('Expected distinct three-stage PhotoQuilt lines in the Site catalog')
    return catalog, entries, lines


def stage_groups(state, families):
    groups = {family: {} for family in families}
    for depth, field in enumerate(STAGE_FIELDS):
        for row in state.get(field, []):
            family, *coordinates = row['key'].split('-child-')
            if (family not in groups or len(coordinates) != depth or depth in groups[family]
                    or any(not re.fullmatch(r'(?:[0-9]|1[0-5])-(?:[0-9]|1[0-5])', xy) for xy in coordinates)):
                raise ValueError(f'Unexpected PhotoQuilt stage: {row["key"]}')
            group = groups[family]
            if depth and row['key'].rsplit('-child-', 1)[0] != group.get(depth - 1, {}).get('key'):
                raise ValueError(f'PhotoQuilt stage has a different parent: {row["key"]}')
            group[depth] = row
    if state['status'] == 'complete':
        missing = [family for family, group in groups.items() if len(group) != 3]
        if missing:
            raise ValueError(f'Missing completed PhotoQuilt stages for {", ".join(sorted(missing))}')
    return groups


def review_paths(reviews, family):
    return tuple(reviews / family / f'selected-{kind}.json' for kind in REVIEW_STAGES)


def record_paths(group, adapter):
    records = []
    for row in group.values():
        path = Path(row['record']).resolve()
        raw = path.read_bytes()
        run = json.loads(raw)
        if (_sha(raw) != row['run_sha256'] or run['mosaic_sha256'] != row['mosaic_sha256']
                or run['adapter']['sha256'] != adapter):
            raise ValueError(f'Native run record differs from its PhotoQuilt queue receipt: {path}')
        records.append(path)
    return records


def load_manifest(data, entry):
    raw = (data / entry['manifest']).read_bytes()
    if entry.get('manifest_encoding') == 'gzip':
        raw = gzip.decompress(raw)
    if _sha(raw) != entry['manifest_sha256']:
        raise ValueError(f'Manifest differs from its catalog entry: {entry["species"]}')
    return json.loads(raw)


def selected_tile(node, path, kind, binding):
    raw = path.read_bytes()
    review = json.loads(raw)
    coord, rgb = reviewed_crop(path, review, kind, node, binding)
    tiles = {(tile['row'], tile['col']): tile for tile in node['tiles']}
    tile = tiles.get(coord)
    if tile is None or tile['source_pixels_sha256'] != rgb:
        raise ValueError(f'The {kind} review differs from the exported native tile: {path}')
    return tile, _sha(raw)


def validate_cycle(manifest, group, line, review_files, adapter, reference):
    base, middle, family = line
    nodes = manifest['nodes']
    root_id = manifest['root_id']
    provenance = manifest['provenance']
    if (manifest['schema_version'] != 1 or manifest['species'] != family or manifest['method'] != METHOD
            or manifest['complete'] is not True or root_id != 'root' or len(nodes) != 3
            or manifest['run_hash'] != _sha(_json(provenance))
            or provenance['implementation'] != reference['implementation']
            or provenance['source_target_sha256'] != reference['source_target_sha256']):
        raise ValueError(f'Invalid three-stage native PhotoQuilt manifest for {family}')
    node_id = root_id
    parent_id, parent_tile = None, None
    receipt = {'root_species': family, 'nested_species': middle, 'base_species': base, 'nodes': {}}
    for depth, (source, tiles, kind, path) in enumerate(zip(
        (family, middle, base), (middle, base, family), REVIEW_STAGES, review_files,
    )):
        node = nodes[node_id]
        binding = provenance if depth == 0 else provenance['children'][node_id]
        settings = ('upstream_commit', 'native_tile_size', 'parameters', 'reference_pipeline')
        if any(binding[key] != reference[key] for key in settings):
            raise ValueError(f'PhotoQuilt generation settings differ from the deployed reference: {family}/{node_id}')
        run = group[depth]
        if (node['id'], node['species'], node['tile_species'], node['parent_id'], node['parent_tile']) != (
                node_id, source, tiles, parent_id, parent_tile):
            raise ValueError(f'Invalid PhotoQuilt lineage for {family}/{node_id}')
        if (node['grid'], node['width'], node['height']) != (GRID, GRID * TILE_SIZE, GRID * TILE_SIZE):
            raise ValueError(f'Expected a native 16×16 PhotoQuilt node for {family}/{node_id}')
        coords = set()
        for tile in node['tiles']:
            row, col = tile['row'], tile['col']
            if (type(row) is not int or type(col) is not int or (row, col) in coords
                    or tile['image'] != f'nodes/{node_id}/tiles/{row}_{col}.avif'):
                raise ValueError(f'Invalid native tile for {family}/{node_id} at {row}, {col}')
            coords.add((row, col))
        if coords != COORDINATES:
            raise ValueError(f'Incomplete native tile grid for {family}/{node_id}')
        if (binding['source_run_sha256'], binding['source_mosaic_sha256'], binding['adapter']) != (
                run['run_sha256'], run['mosaic_sha256'], provenance['adapter']
        ) or binding['adapter']['sha256'] != adapter:
            raise ValueError(f'PhotoQuilt node differs from its queued native run: {family}/{node_id}')
        tile, review_sha = selected_tile(node, path, kind, binding)
        coord = [tile['row'], tile['col']]
        receipt['nodes'][source] = {
            'id': node_id, 'run_sha256': binding['source_run_sha256'],
            'mosaic_sha256': binding['source_mosaic_sha256'], 'target_sha256': binding['source_target_sha256'],
            'selected_tile': coord, 'review_sha256': review_sha, 'tile_rgb_sha256': tile['source_pixels_sha256'],
            'image_sha256': tile['image_sha256'], 'tile_quality': binding['display_tile_quality'],
            'link_tile_quality': binding['display_link_tile_quality'], 'tile_speed': binding['display_tile_speed'],
        }
        links = [item for item in node['tiles'] if item['child_id'] is not None]
        if depth < 2:
            child_id = f'{node_id}-{coord[0]}-{coord[1]}'
            expected_key = f'{run["key"]}-child-{coord[0]}-{coord[1]}'
            if links != [tile] or tile['child_id'] != child_id or group[depth + 1]['key'] != expected_key:
                raise ValueError(f'Broken ordinary PhotoQuilt link for {family}/{node_id}')
            if depth == 1:
                third = provenance['children'][child_id]
                fields = ('parent_run_sha256', 'parent_mosaic_sha256', 'parent_review_sha256', 'parent_tile_rgb_sha256')
                observed = tuple(third[key] for key in fields)
                if observed != (run['run_sha256'], run['mosaic_sha256'], review_sha, tile['source_pixels_sha256']):
                    raise ValueError(f'Base mosaic differs from its reviewed PhotoQuilt crop: {family}')
            parent_id, parent_tile, node_id = node_id, coord, child_id
        else:
            repeat = {'from_node': node_id, 'tile': coord, 'to_node': root_id}
            if links or repeat != manifest['repeat'] or review_sha != provenance['repeat_review_sha256']:
                raise ValueError(f'Broken repeat PhotoQuilt link for {family}')
            receipt['repeat'] = repeat
    return receipt


def overlay_entry(overlay, family):
    [entry] = [row for row in read(overlay / 'catalog.json')['gallery']
               if (row['species'], row['method']) == (family, METHOD)]
    if entry['manifest'] != f'gallery/{family}/{METHOD}/manifest.json':
        raise ValueError(f'Unexpected raw export path for {family}')
    return entry


def inspect_overlay(overlay, entry, old_dist, old, group, line, review_files, adapter):
    reference = load_manifest(old_dist / 'data', old)['provenance']
    manifest = load_manifest(overlay, entry)
    if entry['preview'] != f'{Path(entry["manifest"]).parent.as_posix()}/nodes/root/preview.avif':
        raise ValueError(f'Unexpected PhotoQuilt catalog preview: {entry["species"]}')
    receipt = validate_cycle(manifest, group, line, review_files, adapter, reference)
    return manifest, receipt


def encode(source, state_path, reviews, output, quality, speed, *, watch=False, family_subset=None):
    _, entries, lines = current_gallery(source)
    families = set(family_subset) if family_subset else entries.keys()
    if not families <= entries.keys() or output.is_relative_to(source):
        raise ValueError('Encode current PhotoQuilt families outside the source Site')
    output.mkdir(parents=True, exist_ok=True)
    chosen = {}
    while True:
        if state_path.is_file():
            state = read(state_path)
            if state['status'] in {'failed', 'blocked'}:
                raise ValueError('Native PhotoQuilt queue did not complete')
            adapter = state['adapter']['sha256']
            groups = stage_groups(state, entries.keys())
            for family in sorted(families - chosen.keys()):
                review_files = review_paths(reviews, family)
                group = groups[family]
                if len(group) != 3 or not all(path.is_file() for path in review_files):
                    continue
                overlay = output / family
                if not overlay.exists():
                    records = record_paths(group, adapter)
                    export_photoquilt(source / 'dist' / CATALOG, records[:1], overlay, child_paths=records[1:],
                                      repeat_paths=[review_files[-1]], replace=True, tile_quality=quality, tile_speed=speed)
                _, receipt = inspect_overlay(overlay, overlay_entry(overlay, family), source / 'dist',
                                             entries[family], group, lines[family], review_files, adapter)
                if any((node['tile_quality'], node['tile_speed']) != (quality, speed)
                       for node in receipt['nodes'].values()):
                    raise ValueError(f'Existing {family} overlay uses a different display profile')
                chosen[family] = str(overlay)
                print(f'Encoded {family} at q{quality}/s{speed} ({len(chosen)}/{len(families)})', file=sys.stderr)
            if chosen.keys() == families:
                return chosen
            if state['status'] == 'complete':
                raise ValueError('Completed PhotoQuilt queue is missing reviewed links')
        if not watch:
            return chosen
        time.sleep(8)


def verify_packed_node(dist, folder, node, *, ordinary_tile_size=TILE_SIZE):
    tiles = {(tile['row'], tile['col']): tile for tile in node['tiles']}
    for pack_row in range(GRID // BLOCK_SIZE):
        for pack_col in range(GRID // BLOCK_SIZE):
            path = dist / folder / 'nodes' / node['id'] / 'packs' / f'{pack_row}_{pack_col}.bin'
            raw = gzip.decompress(path.read_bytes())
            sizes = struct.unpack_from(f'<{TILE_COUNT}I', raw)
            offset = TILE_COUNT * 4
            for slot, size in enumerate(sizes):
                row, col = divmod(slot, BLOCK_SIZE)
                tile = tiles[(pack_row * BLOCK_SIZE + row, pack_col * BLOCK_SIZE + col)]
                content = raw[offset:offset + size]
                if _sha(content) != tile['image_sha256']:
                    raise ValueError(f'Packed PhotoQuilt tile differs from its manifest: {path}')
                dimensions = {(TILE_SIZE, TILE_SIZE)}
                if not tile['child_id']:
                    dimensions.add((ordinary_tile_size, ordinary_tile_size))
                with Image.open(BytesIO(content)) as image:
                    if image.format != 'AVIF' or image.size not in dimensions:
                        raise ValueError(f'Packed tile has an unexpected AVIF size: {path}')
                offset += size
            if offset != len(raw):
                raise ValueError(f'Unexpected bytes in PhotoQuilt tile pack: {path}')


def install_cycle(dist, overlay, entry, manifest):
    with TemporaryDirectory(dir=dist.parent, prefix='.photoquilt-overlay-') as temporary:
        source = Path(temporary)
        (source / 'data').symlink_to(overlay.resolve(), target_is_directory=True)
        packs = pack_manifest(source, dist, entry, set())
        packed = load_manifest(dist / 'data', entry)
        if packed != manifest or packs != len(manifest['nodes']) * (GRID // BLOCK_SIZE) ** 2:
            raise ValueError(f'Incomplete packed PhotoQuilt manifest for {entry["species"]}')
        folder = Path('data') / Path(entry['manifest']).parent
        for node in manifest['nodes'].values():
            for kind in ('preview', 'target'):
                if node[kind] != f'nodes/{node["id"]}/{kind}.avif':
                    raise ValueError(f'Unexpected PhotoQuilt {kind} path for {entry["species"]}')
                path = folder / node[kind]
                if file_sha256(source / path) != node[f'{kind}_sha256']:
                    raise ValueError(f'Native PhotoQuilt {kind} differs from its manifest: {path}')
                shutil.copy2(source / path, dist / path)
            verify_packed_node(dist, folder, node)
    paths = [path for path in (dist / folder).rglob('*') if path.is_file()]
    return {'tile_packs': packs, 'manifest_sha256': entry['manifest_sha256'],
            'packed_asset_bytes': sum(path.stat().st_size for path in paths)}


def verify_archive(project, archive):
    expected = {path.relative_to(project).as_posix() for path in (project / 'dist').rglob('*') if path.is_file()}
    hosted = f'dist/{HOSTING.as_posix()}'
    expected.add(hosted)
    file_count = len(expected)
    with gzip.open(archive, 'rb') as zipped:
        with tarfile.open(fileobj=zipped, mode='r|') as tar:
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in expected:
                    raise ValueError(f'Unexpected Site archive member: {member.name}')
                payload = tar.extractfile(member).read()
                matches = json.loads(payload) == read(project / HOSTING) if member.name == hosted else (
                    payload == (project / member.name).read_bytes()
                )
                if not matches:
                    raise ValueError(f'Archive bytes differ from the PhotoQuilt candidate: {member.name}')
                expected.remove(member.name)
        while zipped.read(1024 * 1024):
            pass
        expanded = zipped.tell()
    if expected:
        raise ValueError(f'Site archive is missing {len(expected)} files')
    compressed = archive.stat().st_size
    return {'path': str(archive), 'sha256': file_sha256(archive), 'compressed_bytes': compressed,
            'expanded_bytes': expanded, 'budget_bytes_each': LIMIT, 'expanded_headroom': LIMIT - expanded,
            'compressed_headroom': LIMIT - compressed, 'static_files': file_count,
            'within_budget': max(compressed, expanded) <= LIMIT}


def candidate(source, state_path, reviews, encoded, output, archive, report, *, packager=PACKAGER):
    if (any(path.exists() or path.is_relative_to(source) for path in (output, archive, report))
            or len({output, archive, report}) != 3
            or any(path.is_relative_to(output) for path in (archive, report))
            or encoded.is_relative_to(output) or output.is_relative_to(encoded)):
        raise ValueError('Choose new independent candidate, archive and report destinations outside the Site')
    catalog, entries, lines = current_gallery(source)
    state = read(state_path)
    if state['status'] != 'complete' or read(source / HOSTING).get('static') != {'directory': 'dist'}:
        raise ValueError('Expected a complete native queue and static hosting source')
    adapter = state['adapter']['sha256']
    groups = stage_groups(state, entries.keys())
    source_dist = source / 'dist'
    sample_paths = set()
    for base, middle, family in lines.values():
        for species in (base, middle):
            binding = catalog['generated_views'][species][METHOD]
            if binding['root_species'] != family:
                raise ValueError(f'Old PhotoQuilt catalog view belongs to a different family: {species}')
            if 'sample' in binding:
                expected = f'dex/samples/{METHOD}/{base}.avif'
                if species != base or binding['sample'] != expected:
                    raise ValueError(f'Unexpected old PhotoQuilt sample path for {species}')
                sample_paths.add(Path('data') / expected)
    replaced_folders = {Path('data/gallery') / family / METHOD for family in entries}
    for path in (output, archive, report):
        path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.photoquilt-candidate-') as temporary:
        project = Path(temporary) / 'project'
        dist = project / 'dist'
        (project / HOSTING).parent.mkdir(parents=True)
        shutil.copy2(source / HOSTING, project / HOSTING)
        preserved = {}
        for path in sorted(source_dist.rglob('*')):
            relative = path.relative_to(source_dist)
            if path.is_symlink():
                raise ValueError(f'Unexpected source symlink: {path}')
            if (path.is_file() and relative != CATALOG and relative not in sample_paths
                    and not any(folder in relative.parents for folder in replaced_folders)):
                dest = dist / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                preserved[relative] = file_sha256(path)
                shutil.copy2(path, dest)
        receipts = []
        for index, old in enumerate(catalog['gallery']):
            if old['method'] != METHOD:
                continue
            family = old['species']
            base, middle, _ = line = lines[family]
            overlay = encoded / family
            entry = overlay_entry(overlay, family)
            record_paths(groups[family], adapter)
            manifest, receipt = inspect_overlay(overlay, entry, source_dist, old, groups[family], line,
                                                review_paths(reviews, family), adapter)
            receipt.update(install_cycle(dist, overlay, entry, manifest))
            catalog['gallery'][index] = entry
            for species in (base, middle):
                catalog['generated_views'][species][METHOD] = {
                    'root_species': family, 'node_id': receipt['nodes'][species]['id'],
                }
            receipts.append(receipt)
        for path, digest in preserved.items():
            if file_sha256(dist / path) != digest or file_sha256(source_dist / path) != digest:
                raise ValueError(f'Unrelated static Site asset changed: {path}')
        (dist / CATALOG).write_bytes(_json(catalog))
        _publish_directory(project, output)

    subprocess.run(['node', str(packager), str(output), str(archive)], check=True, stdout=subprocess.PIPE,
                   env={**os.environ, 'TMPDIR': str(output.parent)})
    measurements = verify_archive(output, archive)
    result = {'candidate': str(output), 'archive': measurements, 'model_sha256': adapter,
              'catalog_sha256': file_sha256(output / 'dist' / CATALOG), 'preserved_files': len(preserved),
              'photoquilt_lines': len(receipts), 'native_mosaics': 3 * len(receipts),
              'native_tiles': 3 * len(receipts) * GRID ** 2, 'repeat_links': len(receipts),
              'direct_earlier_stage_views': 2 * len(receipts),
              'tile_packs': sum(item['tile_packs'] for item in receipts), 'families': receipts}
    _publish_report(report, _json(result))
    if not measurements['within_budget']:
        raise ValueError(f'Expanded Site archive exceeds {LIMIT} bytes: {measurements["expanded_bytes"]}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=ROOT / 'web', type=Path, help='Existing packed Site checkout')
    parser.add_argument('--state', required=True, type=Path, help='Native queue state JSON')
    parser.add_argument('--reviews', required=True, type=Path, help='Folder containing reviewed links by family')
    modes = parser.add_subparsers(dest='mode', required=True)
    encoder = modes.add_parser('encode', help='Encode ready native families in an independent directory')
    encoder.add_argument('--output', required=True, type=Path)
    encoder.add_argument('--quality', default=10, type=int, choices=range(1, 101), metavar='1–100')
    encoder.add_argument('--speed', default=6, type=int, choices=range(11), metavar='0–10')
    encoder.add_argument('--family', action='append')
    encoder.add_argument('--watch', action='store_true')
    release = modes.add_parser('candidate', help='Build and audit a complete packed Site without publishing')
    for name in ('encoded', 'output', 'archive', 'report'):
        release.add_argument(f'--{name}', required=True, type=Path)
    release.add_argument('--packager', default=PACKAGER, type=Path)
    args = parser.parse_args()
    inputs = (args.source.resolve(), args.state.resolve(), args.reviews.resolve())
    try:
        if args.mode == 'encode':
            result = encode(*inputs, args.output.resolve(), args.quality, args.speed,
                            watch=args.watch, family_subset=args.family)
        else:
            result = candidate(*inputs, args.encoded.resolve(), args.output.resolve(),
                               args.archive.resolve(), args.report.resolve(), packager=args.packager.resolve())
        print(_json(result).decode())
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
