"""Render and pack the Gen I gallery from verified text-to-image targets."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256
from pokemon_mosaic.web_export import _json, _sha
from scripts.pack_photoquilt_family import pack_family
from scripts.render_photoquilt_gen1 import GRID, LAUNCHER, check_plan, read, upstream_proof, verify_model

PACKER = ROOT / 'scripts/pack_photoquilt_family.py'
TARGET_PROFILE = 'gen1-sd2-prompt-targets'
IMAGE_SIZE = 512


def verify_generated_target(species, target, weights_hash):
    if (
        target.get('source') != 'text-to-image' or target.get('model') != MODEL_ID
        or target.get('model_revision') != MODEL_REVISION or target.get('unet_sha256') != weights_hash
        or not isinstance(target.get('prompt'), str) or not target['prompt'].strip()
        or type(target.get('seed')) is not int or target['seed'] < 0
        or {'mask_path', 'mask_sha256', 'portrait_sha256'} & target.keys()
    ):
        raise ValueError(f'Expected a prompt-generated target and matching model receipt for {species}')
    path = Path(target['path'])
    if file_sha256(path) != target['sha256']:
        raise ValueError(f'Target file changed for {species}')
    with Image.open(path) as image:
        if (
            (image.format, image.mode, image.size) != ('PNG', 'RGB', (IMAGE_SIZE, IMAGE_SIZE))
            or hashlib.sha256(image.tobytes()).hexdigest() != target['rgb_sha256']
        ):
            raise ValueError(f'Target pixels changed for {species}')


def choose_links(records):
    """Choose the closest tile to each next mosaic's preview, including the repeat."""
    thumbnails = []
    for record in records:
        with Image.open(record['mosaic']) as image:
            thumbnails.append(np.asarray(
                image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BOX), dtype=np.float32,
            ))
    tile = IMAGE_SIZE // GRID
    links = []
    for index, parent in enumerate(thumbnails):
        child = thumbnails[(index + 1) % len(thumbnails)]
        cover = child.reshape(tile, GRID, tile, GRID, 3).mean(axis=(1, 3))
        cells = parent.reshape(GRID, tile, GRID, tile, 3).transpose(0, 2, 1, 3, 4)
        distance = np.abs(cells - cover).mean(axis=(2, 3, 4))
        for side in (0, -1):
            distance += 0.2 * np.abs(cells[:, :, side] - cover[side]).mean(axis=(2, 3))
            distance += 0.2 * np.abs(cells[:, :, :, side] - cover[:, side]).mean(axis=(2, 3))
        row, col = np.unravel_index(np.argmin(distance), (GRID, GRID))
        links.append([int(row), int(col)])
    return links


def validate_plan(path, model):
    plan = read(path)
    if plan.get('portrait_target_profile') != TARGET_PROFILE:
        raise ValueError('Use a plan written by generate_photoquilt_targets.py')
    receipt = plan['target_provenance']
    provenance_path = Path(receipt['path'])
    if file_sha256(provenance_path) != receipt['sha256']:
        raise ValueError('The target provenance receipt changed')
    plan, _ = check_plan(path)
    model, checkpoint = verify_model(model, plan)
    targets = plan['portrait_targets']
    species = {name for line in plan['paths'].values() for name in line}
    provenance = read(provenance_path)
    if (
        set(targets) != species or provenance['species'] != targets
        or provenance['target_count'] != len(species)
        or provenance['model_checkpoint'] != checkpoint
    ):
        raise ValueError('The generation plan must cover all 126 gallery species')
    for name, target in targets.items():
        verify_generated_target(name, target, checkpoint['sha256'])
    for family, root in plan['targets'].items():
        if any(root[key] != targets[family][key] for key in ('path', 'sha256')):
            raise ValueError(f'Root binding differs from the generated target for {family}')
    return plan, model, checkpoint


def render_node(family, species, args, plan, model, checkpoint, state, native, update, lock_fd):
    stage = native / species
    receipt = stage / 'run.json'
    target = plan['portrait_targets'][species]
    line = plan['paths'][family]
    log = args.work / 'logs' / f'{family}-{species}.log'
    if not receipt.is_file():
        if stage.exists():
            shutil.rmtree(stage)
        command = [
            sys.executable, '-u', str(LAUNCHER), family, '--portrait-species', species,
            '--full-model', str(model), '--gen1-plan', str(args.plan), '--output-root', str(native),
        ]
        update(status='rendering', active_family=family, active_species=species, active_log=str(log))
        print(f'Rendering {family}/{species} ({state["mosaics_validated"] + 1}/{state["total_mosaics"]})', flush=True)
        with log.open('ab') as stream:
            subprocess.run(command, cwd=ROOT, check=True, stdin=subprocess.DEVNULL, stdout=stream,
                           stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
    record = read(receipt)
    if (
        not upstream_proof(record, checkpoint, state['plan_sha256'], state['launcher_sha256'])
        or record['gen1_line'] != line or record['species'] != species
        or record['tile_species'] != line[line.index(species) - 1]
        or record['portrait_target'] != target or record['target'] != target['path']
        or record['target_sha256'] != target['sha256']
        or file_sha256(Path(record['mosaic'])) != record['mosaic_sha256']
    ):
        raise RuntimeError(f'Native render receipt failed verification for {family}/{species}')
    update(mosaics_validated=state['mosaics_validated'] + 1)
    print(f'Verified {family}/{species} ({record["elapsed_seconds"]:.0f}s)', flush=True)
    return receipt, record


def verify_pack_receipt(folder, family, line, state):
    proof = read(folder / 'receipt.json')
    inputs = read(folder / 'input-bindings.json')
    if (
        proof['family'] != family or proof['line'] != line
        or proof['plan_sha256'] != state['plan_sha256'] or proof['model_sha256'] != state['model_sha256']
        or proof['input_sha256'] != _sha(_json(inputs))
        or proof['native_records'] != [row['sha256'] for row in inputs['runs']]
        or len(proof['native_records']) != len(line)
        or proof['tiles'] != len(line) * GRID ** 2 or inputs['helper_sha256'] != state['packer_sha256']
        or not proof['files'] or any(file_sha256(folder / name) != digest for name, digest in proof['files'].items())
    ):
        raise ValueError(f'Existing packed family does not match this run: {family}')
    for index, digest in enumerate(proof['native_records']):
        path = folder / 'native-records' / f'{index}.json'
        native = read(path)
        if file_sha256(path) != digest or native['launcher_sha256'] != state['launcher_sha256']:
            raise ValueError(f'Existing native record does not match this run: {path}')
    return proof


def run(args, state, update, lock_fd):
    plan, model, checkpoint = validate_plan(args.plan, args.model)
    paths = plan['paths']
    families = args.family or ['charizard', *(name for name in paths if name != 'charizard')]
    if set(families) - paths.keys() or len(families) != len(set(families)):
        raise ValueError('Choose distinct terminal species listed in the generated plan')
    if args.stage and (len(families) != 1 or args.stage not in paths[families[0]]):
        raise ValueError('Use --stage with one evolutionary family that includes that species')

    update(plan_sha256=file_sha256(args.plan), launcher_sha256=file_sha256(LAUNCHER),
           packer_sha256=file_sha256(PACKER), model_sha256=checkpoint['sha256'],
           total_families=len(families), total_mosaics=1 if args.stage else sum(len(paths[name]) for name in families))
    for folder in ('logs', 'packed', 'links'):
        (args.work / folder).mkdir(exist_ok=True)
    if args.scratch.is_relative_to(args.work) or args.work.is_relative_to(args.scratch):
        raise ValueError('Use separate scratch and output directories')
    args.scratch.mkdir(parents=True, exist_ok=True)
    owner = args.scratch / '.prompt-gallery-owner.json'
    identity = {
        'work': str(args.work), 'plan_sha256': state['plan_sha256'], 'launcher_sha256': state['launcher_sha256'],
        'model_sha256': checkpoint['sha256'],
    }
    if owner.is_file():
        if read(owner) != identity:
            raise ValueError('Scratch directory belongs to a different gallery run')
    else:
        if any(args.scratch.iterdir()):
            raise ValueError('Choose an empty scratch directory')
        atomic_json(owner, identity)

    completed = {}
    for family in families:
        line = paths[family]
        native = args.scratch / family
        output = args.work / 'packed' / family
        if args.stage:
            receipt, _ = render_node(family, args.stage, args, plan, model, checkpoint, state, native, update, lock_fd)
            update(status='pilot-complete', pilot_receipt=str(receipt), active_log=None)
            return
        if output.is_dir():
            proof = verify_pack_receipt(output, family, line, state)
            update(mosaics_validated=state['mosaics_validated'] + len(line))
        else:
            if shutil.disk_usage(args.scratch).free < 512 * 2**20:
                raise RuntimeError('Insufficient native scratch space for a PhotoQuilt family')
            pairs = [render_node(family, species, args, plan, model, checkpoint, state, native, update, lock_fd)
                     for species in reversed(line)]
            update(status='packing', active_species=None, active_log=None)
            links = args.work / 'links' / f'{family}.json'
            atomic_json(links, {'links': choose_links([record for _, record in pairs])})
            pack_family(family, Path(plan['catalog']).resolve(), args.plan,
                        [path for path, _ in pairs], links, output)
            proof = verify_pack_receipt(output, family, line, state)
        if native.exists():
            shutil.rmtree(native)
        completed[family] = proof
        update(families_packed=len(completed))
        print(f'Packed {family} ({len(completed)}/{len(families)})', flush=True)

    total_tiles = sum(proof['tiles'] for proof in completed.values())
    if state['mosaics_validated'] != state['total_mosaics'] or total_tiles != state['total_mosaics'] * GRID ** 2:
        raise RuntimeError('Packed release counts differ from planned coverage')
    atomic_json(args.work / 'results.json', {
        'plan': str(args.plan), 'plan_sha256': state['plan_sha256'], 'model_sha256': checkpoint['sha256'],
        'family_receipts': {name: str(args.work / 'packed' / name / 'receipt.json') for name in completed},
        'families': len(completed), 'mosaics': state['mosaics_validated'], 'tiles': total_tiles,
    })
    update(status='complete', total_tiles=total_tiles, active_family=None, active_species=None, active_log=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'model', 'work', 'scratch'):
        parser.add_argument(f'--{name}', type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument('--family', action='append')
    parser.add_argument('--stage', help='Render one species and keep its native result for comparison')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    state = {
        'pid': os.getpid(), 'started_unix': time.time(), 'families_packed': 0,
        'mosaics_validated': 0, 'active_family': None, 'active_species': None,
    }

    def update(**changes):
        state.update(changes)
        atomic_json(args.work / 'status.json', state)

    with (args.work / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(status='preflight')
        try:
            run(args, state, update, lock.fileno())
        except Exception as error:
            update(status='failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
