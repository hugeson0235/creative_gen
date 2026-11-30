"""Check an isolated PhotoQuilt Site candidate in Chromium and save its browser receipt."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import file_sha256
from scripts.browser_check import gallery_entries, read_served_document
from scripts.stage_photoquilt_cycles import CATALOG, METHOD, current_gallery, load_manifest

DEPTHS = [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0]
ATLAS_LINES = 12


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def run_check(script, url, log, *options):
    with log.open('x') as stream:
        process = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--url', url, *map(str, options)],
                                 cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise ValueError(f'{script} failed. Browser diagnostics are in {log}')


def verify_repeat(report, entry, line, digest):
    species = list(reversed(line))
    moves = report['moves']
    roundtrip = report['direct_base_roundtrip']
    expected = list(zip(DEPTHS, DEPTHS[1:]))
    actual = [(move['from_depth'], move['to_depth']) for move in moves]
    direct = [(move['from_depth'], move['to_depth'], move['control'], move['zoom_steps']) for move in roundtrip]
    if (report['page_errors'] or report['synthetic_fixture'] or report['catalog_sha256'] != digest
            or report['manifest_sha256'] != entry['manifest_sha256'] or report['family'] != line[-1]
            or report['species'] != species or report['direct_earlier_records'] != species[1:]
            or actual != expected or direct != [(2, 1, 'wheel', 1), (1, 2, 'wheel', 1)]
            or roundtrip[0]['source_cell'] != roundtrip[1]['source_cell']
            or any((move['from_species'], move['to_species']) != (species[start % 3], species[stop % 3])
                   for (start, stop), move in zip(actual, moves))
            or any(not 0 <= move['max_alignment_delta_css_px'] < 0.02 for move in moves + roundtrip)):
        raise ValueError(f'Browser did not verify the candidate PhotoQuilt cycle for {line[-1]}')
    return {
        'family': line[-1], 'manifest_sha256': entry['manifest_sha256'],
        'earlier_records': report['direct_earlier_records'], 'cycle_transitions': len(moves),
        'direct_base_roundtrip': roundtrip,
        'max_alignment_delta_css_px': max(move['max_alignment_delta_css_px'] for move in moves + roundtrip),
    }


def verify_project(project, output, *, families=(), jobs=2):
    if output.exists() or output.is_relative_to(project):
        raise ValueError('Choose a new browser evidence directory outside the candidate')
    dist = project / 'dist'
    catalog_path = dist / CATALOG
    raw = catalog_path.read_bytes()
    catalog, digest = read_served_document(raw)
    _, entries, lines = current_gallery(project)
    chosen = set(families) if families else entries.keys()
    if not chosen <= entries.keys():
        raise ValueError('Browser checks require existing PhotoQuilt catalog line names')
    for family in chosen:
        manifest = load_manifest(dist / 'data', entries[family])
        if not manifest.get('repeat') or manifest.get('synthetic_browser_fixture'):
            raise ValueError(f'The candidate has no rendered PhotoQuilt cycle for {family}')
    pairs = gallery_entries(catalog)
    expected = {(row['species'], row['method']): row for row in pairs}
    output.mkdir(parents=True)
    handler = partial(QuietHandler, directory=dist)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}/'
        try:
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                futures = [executor.submit(run_check, 'browser_check.py', url, output / 'gallery.log',
                                           '--output', output / 'gallery', '--all-mobile-pairs')]
                for family in sorted(chosen):
                    futures.append(executor.submit(
                        run_check, 'browser_repeat_check.py', url, output / f'{family}.log',
                        '--output', output / f'{family}.json', '--family', family, '--one-wheel-roundtrip',
                    ))
                try:
                    for future in as_completed(futures):
                        future.result()
                except Exception:
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            server.shutdown()
            thread.join()
    gallery = json.loads((output / 'gallery/report.json').read_bytes())
    if (gallery['served_catalog']['sha256'] != digest or gallery['page_errors']
            or file_sha256(catalog_path) != digest):
        raise ValueError('The desktop or mobile browser did not see the candidate catalog')
    for key in ('tested_pairs', 'tested_mobile_pairs'):
        observed = [(row['species'], row['method']) for row in gallery[key]]
        if set(observed) != expected.keys() or len(observed) != len(expected):
            raise ValueError(f'Browser did not exercise every candidate gallery pair in {key}')
    manifests = {f'{species}/{method}': row['manifest_sha256'] for (species, method), row in expected.items()}
    if {name: receipt['sha256'] for name, receipt in gallery['served_manifests'].items()} != manifests:
        raise ValueError('The browser did not see all manifests from the candidate catalog')
    repeats = [verify_repeat(json.loads((output / f'{family}.json').read_bytes()), entries[family],
                             lines[family], digest) for family in sorted(chosen)]
    result = {
        'passed': True, 'complete': chosen == entries.keys() and len(chosen) == ATLAS_LINES,
        'candidate': str(project), 'catalog_sha256': digest, 'reports': str(output),
        'gallery_views': len(expected), 'mobile_gallery_views': len(expected),
        'photoquilt_lines': len(repeats), 'earlier_photoquilt_records': 2 * len(repeats),
        'cycle_transitions': sum(row['cycle_transitions'] for row in repeats),
        'served_manifest_sha256': manifests, 'families': repeats,
    }
    with (output / 'report.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--family', action='append', help='Run repeat smoke for only this family')
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    try:
        result = verify_project(args.project.resolve(), args.output.resolve(), families=args.family, jobs=args.jobs)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('served_manifest_sha256', 'families')},
                     indent=2))


if __name__ == '__main__':
    main()
