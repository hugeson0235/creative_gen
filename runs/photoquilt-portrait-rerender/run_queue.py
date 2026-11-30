"""Run and checkpoint every Gen I PhotoQuilt portrait in the release plan."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import atomic_json, file_sha256
from scripts.render_photoquilt_gen1 import LAUNCHER, upstream_proof, verify_model

GRID = 16
NATIVE = Path('/dev/shm/creativegen-photoquilt-portrait-rerender')


def read(path):
    return json.loads(path.read_bytes())


def choose_links(records):
    """Match the incoming mosaic to a generated background cell in its parent."""
    with_images = []
    for record in records:
        with Image.open(record['mosaic']) as image:
            with_images.append(np.asarray(image.resize((512, 512), Image.Resampling.BOX), dtype=np.float32))

    side = 512 // GRID
    links = []
    for index, (record, source) in enumerate(zip(records, with_images)):
        child = with_images[(index + 1) % len(records)]
        cover = child.reshape(side, GRID, side, GRID, 3).mean(axis=(1, 3))
        with Image.open(record['portrait_target']['mask_path']) as mask:
            occupied = np.asarray(mask.convert('L').resize((GRID, GRID), Image.Resampling.BOX))
        cells = source.reshape(GRID, side, GRID, side, 3).transpose(0, 2, 1, 3, 4)
        difference = np.abs(cells - cover).mean(axis=(2, 3, 4))
        difference += 0.20 * (
            np.abs(cells[:, :, 0] - cover[0]).mean(axis=(2, 3))
            + np.abs(cells[:, :, -1] - cover[-1]).mean(axis=(2, 3))
            + np.abs(cells[:, :, :, 0] - cover[:, 0]).mean(axis=(2, 3))
            + np.abs(cells[:, :, :, -1] - cover[:, -1]).mean(axis=(2, 3))
        )
        candidates = np.where(occupied <= 25, difference, np.inf)
        row, col = np.unravel_index(np.argmin(candidates if np.isfinite(candidates).any() else difference), (GRID, GRID))
        links.append([int(row), int(col)])
    return links


def update(state, **values):
    state.update(values)
    atomic_json(WORK / 'status.json', state)


def render_stage(options, state, plan, model, checkpoint, family, line, species):
    native = NATIVE / family
    stage = native / species
    record_path = stage / 'run.json'
    target = plan['portrait_targets'][species]
    log_path = WORK / 'logs' / f'{family}-{species}.log'
    if not record_path.is_file():
        args = [
            sys.executable, '-u', str(LAUNCHER), family, '--portrait-species', species,
            '--full-model', str(model), '--gen1-plan', str(options.plan), '--output-root', str(native),
        ]
        update(state, status='rendering', active_family=family, active_species=species, active_log=str(log_path))
        for attempt in (1, 2):
            if stage.exists():
                shutil.rmtree(stage)
            if shutil.disk_usage(NATIVE).free < 512 * 2**20:
                raise RuntimeError('Less than 512 MiB of free render scratch')
            print(f'Rendering {family}/{species} ({state["mosaics_validated"] + 1}/128), attempt {attempt}', flush=True)
            with log_path.open('a', encoding='utf-8') as log:
                print(f'Attempt {attempt} at {time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}', file=log, flush=True)
                result = subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                break
            print(f'Render exited {result.returncode}. See {log_path}', flush=True)
        else:
            raise RuntimeError(f'Both render attempts failed for {family}/{species}')
    run = read(record_path)
    if (
        not upstream_proof(run, checkpoint, state['plan_sha256'], state['launcher_sha256'])
        or run['gen1_line'] != line or run['species'] != species
        or run['tile_species'] != line[line.index(species) - 1]
        or run['portrait_target'] != target or run['target'] != target['path']
        or run['target_sha256'] != target['sha256']
        or file_sha256(Path(run['mosaic'])) != run['mosaic_sha256']
    ):
        raise RuntimeError(f'Invalid native render proof for {family}/{species}')
    update(state, mosaics_validated=state['mosaics_validated'] + 1)
    print(f'Verified {family}/{species} (official inference {run["elapsed_seconds"]:.0f}s)', flush=True)
    return record_path, run


def verify_pack(output, family, line, state):
    receipt = read(output / 'receipt.json')
    if (
        receipt['family'] != family or receipt['line'] != line
        or receipt['plan_sha256'] != state['plan_sha256']
        or receipt['model_sha256'] != state['model_sha256']
        or receipt['tiles'] != len(line) * GRID**2
        or not receipt['files']
        or any(file_sha256(output / path) != digest for path, digest in receipt['files'].items())
    ):
        raise RuntimeError(f'Invalid packed output for {family}')
    return receipt


def run_queue(options, state):
    plan = read(options.plan)
    paths, targets = plan['paths'], plan['portrait_targets']
    catalog = ROOT / plan['catalog']
    catalog_entries = read(catalog)['species']
    ancestry = {record['name']: record['predecessor'] for record in catalog_entries}
    if (
        plan['profile'] != 'gen1-photoquilt-100k'
        or file_sha256(catalog) != plan['catalog_sha256']
        or [record['id'] for record in catalog_entries] != list(range(1, 152))
        or Counter(map(len, paths.values())) != {2: 40, 3: 16}
        or set(targets) != {species for line in paths.values() for species in line} or len(targets) != 126
    ):
        raise RuntimeError('The plan must cover all official Gen I gallery lines and portrait stages')
    for family, line in paths.items():
        if (
            family != line[-1] or [ancestry[species] for species in line] != [None, *line[:-1]]
            or set(plan['prompts'][family]['species']) != set(line)
        ):
            raise RuntimeError(f'Unexpected evolution path or prompts for {family}')
    for species, target in targets.items():
        if (file_sha256(Path(target['path'])) != target['sha256']
                or file_sha256(Path(target['mask_path'])) != target['mask_sha256']):
            raise RuntimeError(f'Portrait target differs from plan for {species}')

    model, checkpoint = verify_model(options.model, plan)
    update(state, plan_sha256=file_sha256(options.plan), model_sha256=checkpoint['sha256'],
           launcher_sha256=file_sha256(LAUNCHER))
    NATIVE.mkdir(mode=0o700, exist_ok=True)
    for folder in ('logs', 'packed', 'links'):
        (WORK / folder).mkdir(exist_ok=True)

    families = ['charizard', *(family for family in paths if family != 'charizard')]
    completed = {}
    render_started = time.monotonic()
    for family in families:
        line = paths[family]
        output = WORK / 'packed' / family
        if output.exists():
            completed[family] = verify_pack(output, family, line, state)
            update(state, mosaics_validated=state['mosaics_validated'] + len(line))
        else:
            pairs = [render_stage(options, state, plan, model, checkpoint, family, line, species)
                     for species in reversed(line)]
            update(state, status='packing', active_family=family, active_species=None, active_log=None)
            links_path = WORK / 'links' / f'{family}.json'
            atomic_json(links_path, {'links': choose_links([run for _, run in pairs])})
            args = [
                sys.executable, '-u', str(WORK / 'pack_family.py'), '--family', family, '--catalog', str(catalog),
                '--cache-input', str(options.plan), '--output', str(output), '--links', str(links_path),
                '--quality', '12', '--speed', '6',
            ]
            for record_path, _ in pairs:
                args += ['--run', str(record_path)]
            subprocess.run(args, cwd=ROOT, check=True)
            completed[family] = verify_pack(output, family, line, state)
            shutil.rmtree(NATIVE / family)
        update(state, families_packed=len(completed))
        print(f'Packed {family} ({len(completed)}/56) after {time.monotonic() - render_started:.0f}s', flush=True)

    total_tiles = sum(receipt['tiles'] for receipt in completed.values())
    if len(completed) != 56 or state['mosaics_validated'] != 128 or total_tiles != 32768:
        raise RuntimeError('Unexpected verified release counts')
    atomic_json(WORK / 'results.json', {
        'plan': str(options.plan), 'plan_sha256': state['plan_sha256'], 'model_sha256': state['model_sha256'],
        'family_receipts': {family: str(WORK / 'packed' / family / 'receipt.json') for family in completed},
        'families': len(completed), 'mosaics': state['mosaics_validated'], 'tiles': total_tiles,
    })
    update(state, status='complete', total_tiles=total_tiles)
    print('All 56 lines, 128 mosaics and 32768 tiles verified and packed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    options = parser.parse_args()
    with (WORK / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {
            'pid': os.getpid(), 'started_unix': time.time(), 'total_families': 56, 'total_mosaics': 128,
            'families_packed': 0, 'mosaics_validated': 0, 'active_family': None, 'active_species': None,
        }
        update(state, status='preflight')
        try:
            run_queue(options, state)
        except Exception as error:
            update(state, status='failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
