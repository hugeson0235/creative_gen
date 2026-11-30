"""Verify a packed Gen I Pokédex in Chromium and record matching release hashes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from threading import Thread
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import atomic_json, file_sha256
from scripts.browser_check import (gallery_entries, generated_species, read_served_document,
                                   validate_photoquilt_only_catalog)
from scripts.check_photoquilt_cycles import QuietHandler, run_check
from scripts.render_photoquilt_gen1 import check_plan
from scripts.stage_photoquilt_cycles import load_manifest

PLAN = ROOT / 'runs/photoquilt-gen1/release-input/plan.json'
METHOD = 'photoquilt'
COMPLETE_INDEX = {'indexed': 151, 'active': 126, 'inactive': 25}


def evidence_directory(output):
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        output = Path(mkdtemp(prefix='attempt-', dir=output))
    return output


def cycle_nodes(manifest, line):
    family = line[-1]
    ordered = list(reversed(line))
    nodes = {node['species']: node for node in manifest['nodes'].values()}
    if (manifest['species'] != family or manifest['method'] != METHOD or not manifest.get('complete')
            or manifest.get('synthetic_browser_fixture') or len(manifest['nodes']) != len(line)
            or set(nodes) != set(line)):
        raise ValueError(f'No complete rendered cycle for {family}')
    path = [nodes[name] for name in ordered]
    loop = manifest['repeat']
    if (manifest['root_id'] != path[0]['id'] or path[0]['parent_id'] is not None
            or (loop['from_node'], loop['to_node']) != (path[-1]['id'], path[0]['id'])):
        raise ValueError(f'Invalid repeat endpoints for {family}')
    cells = [node['parent_tile'] for node in path[1:]] + [loop['tile']]
    for i, node in enumerate(path):
        child = path[(i + 1) % len(path)]
        cell = cells[i]
        if (node['grid'], node['width'], node['height'], node['tile_species']) != (16, 8192, 8192, child['species']):
            raise ValueError(f'Invalid mosaic geometry or stage species for {family}/{node["species"]}')
        tile = next((tile for tile in node['tiles'] if [tile['row'], tile['col']] == cell), None)
        child_id = child['id'] if i < len(path) - 1 else None
        if (not tile or not tile.get('image') or tile.get('child_id') != child_id
                or (child_id is not None and child['parent_id'] != node['id'])):
            raise ValueError(f'Invalid source tile {cell} for {family}/{node["species"]}')
    return {name: node['id'] for name, node in nodes.items()}, cells


def inspect_catalog(data, catalog, plan, pinned, families, *, no_method_controls=False):
    pairs = {(item['species'], item['method']): item for item in gallery_entries(catalog)}
    if no_method_controls:
        validate_photoquilt_only_catalog(catalog)
    selected = [row['name'] for row in catalog['species']]
    if (catalog['schema_version'] != 1 or selected != list(pinned)
            or [row['id'] for row in catalog['species']] != list(range(1, 152))):
        raise ValueError('Candidate catalog differs from the pinned Gen I Pokédex index')
    roots = {species for species, method in pairs if method == METHOD}
    paths = plan['paths']
    requested = set(families)
    if (len(requested) != len(families) or roots - paths.keys() or requested - roots
            or (not requested and roots != paths.keys())):
        raise ValueError('Expected all 56 planned PhotoQuilt roots or an explicit scope of rendered roots')
    comparisons = pairs.keys() - {(root, METHOD) for root in roots}
    original, _ = read_served_document(Path(plan['catalog']).read_bytes())
    prior_comparisons = {(item['species'], item['method']) for item in original['gallery'] if item['method'] != METHOD}
    if comparisons and (len(comparisons) != 24 or comparisons != prior_comparisons):
        raise ValueError('Comparison methods must have the 24 original gallery pairs, or be absent')

    eligible = {name for line in paths.values() for name in line}
    available = generated_species(catalog)
    index = {'indexed': len(selected), 'active': len(available), 'inactive': len(selected) - len(available)}
    if available - eligible or (not requested and (available != eligible or index != COMPLETE_INDEX)):
        raise ValueError('Candidate catalog does not match the Gen I active and inactive coverage')
    views = catalog.get('generated_views', {})
    bindings = {species: methods[METHOD] for species, methods in views.items() if METHOD in methods}
    if set(bindings) != {name for root in roots for name in paths[root][:-1]}:
        raise ValueError('Missing or unexpected direct PhotoQuilt stage records')

    cycles = {}
    for (species, method), entry in pairs.items():
        if not (data / entry['manifest']).resolve().is_relative_to(data):
            raise ValueError(f'Manifest path is outside the candidate data directory: {entry["manifest"]}')
        manifest = load_manifest(data, entry)
        if (manifest['species'], manifest['method']) != (species, method):
            raise ValueError(f'Gallery manifest disagrees with the {species}/{method} catalog entry')
        if method == METHOD:
            line = paths[species]
            nodes, cells = cycle_nodes(manifest, line)
            tabs = [] if no_method_controls else [name for name in ('guided', 'bootstrap', METHOD) if (species, name) in pairs]
            cycles[species] = {'entry': entry, 'line': line, 'nodes': nodes, 'cells': cells,
                               'bindings': {name: bindings[name] for name in line[:-1]}, 'method_tabs': tabs}
    for species, binding in bindings.items():
        root = binding['root_species']
        if (root not in cycles or species not in paths[root][:-1] or binding.get('sample')
                or binding['node_id'] != cycles[root]['nodes'][species]):
            raise ValueError(f'Direct {species} mosaic has an invalid PhotoQuilt branch')
    manifests = {f'{species}/{method}': item['manifest_sha256'] for (species, method), item in pairs.items()}
    return index, manifests, {root: cycles[root] for root in sorted(requested or roots)}, len(comparisons)


def verify_gallery_report(report, digest, index, manifests, *, no_method_controls=False):
    if report['page_errors'] or report['served_catalog']['sha256'] != digest or report['kanto_index'] != index:
        raise ValueError('The browser did not see the candidate catalog and matching Gen I coverage')
    if no_method_controls and report.get('method_controls_present') is not False:
        raise ValueError('The browser did not verify that method controls were absent')
    for key in ('tested_pairs', 'tested_mobile_pairs'):
        seen = [f'{item["species"]}/{item["method"]}' for item in report[key]]
        if set(seen) != manifests.keys() or len(seen) != len(manifests):
            raise ValueError(f'The browser did not exercise every {key} gallery view')
    observed = {name: item['sha256'] for name, item in report['served_manifests'].items()}
    if observed != manifests:
        raise ValueError('The browser did not see all the candidate manifest bytes')


def matches_move(move, species, cells, start, stop, control):
    return ((move['from_depth'], move['to_depth']) == (start, stop)
            and (move['from_species'], move['to_species']) == (species[start % len(species)], species[stop % len(species)])
            and move['source_cell'] == cells[min(start, stop) % len(cells)] and move['control'] == control
            and type(move['zoom_steps']) is int and move['zoom_steps'] > 0
            and 0 <= move['max_alignment_delta_css_px'] < 0.02)


def verify_repeat_report(report, cycle, digest, *, no_method_controls=False):
    species = list(reversed(cycle['line']))
    family = species[0]
    direct, shared = [], []
    for name in species[1:]:
        binding = cycle['bindings'][name]
        if binding['root_species'] == family:
            direct.append(name)
        else:
            shared.append({'species': name, 'root_species': binding['root_species'], 'node_id': binding['node_id']})
    route = 'direct' if species[-1] in direct else 'branch'
    top = 2 * len(species)
    depths = [*range(top + 1), *range(top - 1, -1, -1)]
    base, parent = len(species) - 1, len(species) - 2
    moves, roundtrip = report['moves'], report['base_roundtrip']
    if (report['page_errors'] or report['synthetic_fixture'] or report['catalog_sha256'] != digest
            or report['manifest_sha256'] != cycle['entry']['manifest_sha256'] or report['family'] != family
            or report['species'] != species or report['default_method'] != METHOD
            or report['method_tabs'] != cycle['method_tabs'] or report['direct_earlier_records'] != direct
            or report['shared_earlier_records'] != shared or report['base_route'] != route
            or report['direct_base_roundtrip'] != (roundtrip if route == 'direct' else [])
            or len(moves) != 2 * top or len(roundtrip) != 2):
        raise ValueError(f'Browser receipt does not cover the expected PhotoQuilt branch for {family}')
    for move, start, stop in zip(moves, depths, depths[1:]):
        control = 'button' if min(start, stop) == top - 2 else 'wheel'
        if not matches_move(move, species, cycle['cells'], start, stop, control):
            raise ValueError(f'Browser did not verify the cycle move {start} to {stop} for {family}')
    for move, (start, stop) in zip(roundtrip, ((base, parent), (parent, base))):
        if not matches_move(move, species, cycle['cells'], start, stop, 'wheel') or move['zoom_steps'] != 1:
            raise ValueError(f'Browser did not verify the one-step base roundtrip for {family}')
    result = {'family': family, 'species': species, 'manifest_sha256': report['manifest_sha256'],
              'direct_earlier_records': direct, 'shared_earlier_records': shared, 'base_route': route,
              'cycle_transitions': len(moves), 'base_roundtrip': roundtrip,
              'max_alignment_delta_css_px': max(item['max_alignment_delta_css_px'] for item in moves + roundtrip)}
    if no_method_controls:
        reverse = report.get('root_reverse_roundtrip', [])
        if (len(reverse) != 2 or reverse[0]['zoom_steps'] != 1 or
                not all(matches_move(move, species, cycle['cells'], start, stop, 'wheel')
                        for move, (start, stop) in zip(reverse, ((0, -1), (-1, 0))))):
            raise ValueError(f'Browser did not verify the reverse root seam for {family}')
        result['root_reverse_roundtrip'] = reverse
        result['max_alignment_delta_css_px'] = max(result['max_alignment_delta_css_px'],
                                                  *(move['max_alignment_delta_css_px'] for move in reverse))
    return result


@contextmanager
def release_url(dist, url):
    if url:
        parsed = urlsplit(url)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment):
            raise ValueError('The release URL must be a base HTTP or HTTPS URL')
        yield url.rstrip('/') + '/'
        return
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=dist)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/'
        finally:
            server.shutdown()
            thread.join()


def verify_project(project, output, plan_path, *, url=None, families=(), jobs=2, no_method_controls=False):
    if output.is_relative_to(project) or jobs not in (1, 2, 3):
        raise ValueError('Choose an evidence directory outside the candidate and one to three browser workers')
    plan_hash = file_sha256(plan_path)
    plan, pinned = check_plan(plan_path)
    data = project / 'dist/data'
    catalog_path = data / 'catalog.json'
    catalog, digest = read_served_document(catalog_path.read_bytes())
    index, manifests, cycles, comparisons = inspect_catalog(data, catalog, plan, pinned, families,
                                                           no_method_controls=no_method_controls)
    reports = evidence_directory(output)
    options = ('--no-method-controls',) if no_method_controls else ()
    with release_url(project / 'dist', url) as address, ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(run_check, 'browser_check.py', address, reports / 'gallery.log',
                                   '--output', reports / 'gallery', '--require-kanto-index', '--all-mobile-pairs', *options)]
        for family in cycles:
            futures.append(executor.submit(run_check, 'browser_repeat_check.py', address, reports / f'{family}.log',
                                           '--output', reports / f'{family}.json', '--family', family,
                                           '--one-wheel-roundtrip', *options))
        try:
            for future in as_completed(futures):
                future.result()
        except Exception:
            for future in futures:
                future.cancel()
            raise
    gallery = json.loads((reports / 'gallery/report.json').read_bytes())
    verify_gallery_report(gallery, digest, index, manifests, no_method_controls=no_method_controls)
    if read_served_document(catalog_path.read_bytes())[1] != digest or file_sha256(plan_path) != plan_hash:
        raise ValueError('Candidate catalog or plan changed during browser verification')
    repeats = [verify_repeat_report(json.loads((reports / f'{family}.json').read_bytes()), cycle, digest,
                                    no_method_controls=no_method_controls)
               for family, cycle in cycles.items()]
    transitions = sum(row['cycle_transitions'] for row in repeats)
    if not families and (len(repeats), transitions) != (56, 512):
        raise ValueError('Full Gen I browser coverage requires 56 cycles and 512 transitions')
    result = {'passed': True, 'complete': not families, 'candidate': str(project), 'url': address,
              'target': 'production' if url else 'candidate', 'catalog_sha256': digest,
              'plan_sha256': plan_hash, 'reports': str(reports), 'kanto_index': index,
              'gallery_views': len(manifests), 'mobile_gallery_views': len(manifests),
              'photoquilt_lines': len(repeats), 'comparison_gallery_views': comparisons,
              'photoquilt_gallery_views': len(manifests) - comparisons,
              'cycle_transitions': transitions, 'served_manifest_sha256': manifests, 'families': repeats}
    if no_method_controls:
        result['method_controls_present'] = False
        result['reverse_seam_transitions'] = sum(len(row['root_reverse_roundtrip']) for row in repeats)
    atomic_json(reports / 'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path, help='Packed candidate project folder with dist/data')
    parser.add_argument('--output', required=True, type=Path, help='Evidence folder outside the candidate')
    parser.add_argument('--plan', default=PLAN, type=Path)
    parser.add_argument('--url', help='Verify the deployed Site against this local candidate instead of starting a server')
    parser.add_argument('--family', action='append', help='Check repeats only for explicitly named terminal species')
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--no-method-controls', action='store_true', help='Require only PhotoQuilt, with no method controls')
    args = parser.parse_args()
    try:
        result = verify_project(args.project.resolve(), args.output.resolve(), args.plan.resolve(), url=args.url,
                                families=args.family or (), jobs=args.jobs, no_method_controls=args.no_method_controls)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('served_manifest_sha256', 'families')}, indent=2))


if __name__ == '__main__':
    main()
