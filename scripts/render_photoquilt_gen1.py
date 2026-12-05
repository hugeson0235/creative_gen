"""Render and verify Gen I PhotoQuilt paths, retaining owned browser packs and source receipts."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256
from scripts.export_photoquilt import stage_run, read_run
from scripts.review_photoquilt_cycles import ClipReviewer, read, review_record, stage_for
from scripts.run_photoquilt import GEN1_TRAINING_STEPS, SOURCE, UPSTREAM_COMMIT, UPSTREAM_DEFAULTS, resolve_full_model
from scripts.stage_photoquilt_cycles import install_cycle, load_manifest

RUN = ROOT / 'runs/photoquilt-gen1'
LAUNCHER = ROOT / 'scripts/run_photoquilt.py'
GRID = 16
CONTROLS = {**UPSTREAM_DEFAULTS, 'width': 8192, 'height': 8192, 'model': MODEL_ID}


def check_plan(path):
    plan = read(path)
    catalog_path = Path(plan['catalog'])
    catalog = read(catalog_path)
    species = {row['name']: row for row in catalog['species']}
    paths = plan['paths']
    if (plan['profile'] != 'gen1-photoquilt-100k' or file_sha256(catalog_path) != plan['catalog_sha256']
            or [row['id'] for row in catalog['species']] != list(range(1, 152))
            or Counter(map(len, paths.values())) != {2: 40, 3: 16}
            or len({name for stages in paths.values() for name in stages}) != 126
            or paths.keys() != plan['targets'].keys() or paths.keys() != plan['prompts'].keys()):
        raise ValueError('Expected the pinned 151-entry Gen I catalog and all 56 release paths')
    for family, stages in paths.items():
        target = plan['targets'][family]
        if (family != stages[-1] or any(name not in species for name in stages)
                or [species[name]['predecessor'] for name in stages] != [None, *stages[:-1]]
                or set(plan['prompts'][family]['species']) != set(stages)
                or file_sha256(Path(target['path'])) != target['sha256']):
            raise ValueError(f'Gen I input bindings differ for {family}')
    return plan, species


def verify_model(model, plan):
    model, provenance = resolve_full_model(model, expected_steps=GEN1_TRAINING_STEPS)
    record = read(model / 'training.json')
    if (record['dataset_metadata_sha256'] != plan['dataset_metadata_sha256']
            or record['training_images'] != 1134 or record['config']['foreground_weight'] != 12
            or record['trainable_parameters'] != 865_910_724 or record['changed_unet_tensors'] != 686):
        raise ValueError('Completed model does not match the verified Gen I training run')
    return model, provenance


def upstream_proof(run, checkpoint, plan_hash, launcher_hash):
    return (run['adapter'] == checkpoint and run['gen1_plan_sha256'] == plan_hash
            and run['launcher_sha256'] == launcher_hash and run['upstream_commit'] == UPSTREAM_COMMIT
            and run['reference_pipeline'] == {'model': MODEL_ID, 'revision': MODEL_REVISION}
            and run['source_sha256'] == file_sha256(SOURCE)
            and run['tiling_sha256'] == file_sha256(SOURCE.parent / 'tiling.py')
            and run['resolved_parameters'] == CONTROLS and run['tile_size'] == 512
            and run['schedule_proof']['verified_unet_tensors'] == 686
            and run['schedule_proof']['verified_unet_parameters'] == 865_910_724
            and run['schedule_proof']['injection_timestep'] == 681)


def render_node(plan_path, family, stages, stage, model, checkpoint, native, work, plan_hash, launcher_hash,
                *, parent_review=None):
    output = native / family
    args = [sys.executable, str(LAUNCHER), family, '--full-model', str(model), '--gen1-plan', str(plan_path),
            '--output-root', str(native)]
    target_plan = read(plan_path)['targets'][family]
    if parent_review is None:
        expected_target = target_plan['sha256']
    else:
        review = read(parent_review)
        crop_kind = 'parent' if parent_review.stem == 'selected-parent' else 'sample'
        row, col = review[f'{crop_kind}_tile']
        previous = Path(review['run']).parent
        output = previous.with_name(f'{previous.name}-child-{row}-{col}')
        expected_target = review[f'{crop_kind}_crop_sha256']
        if stage == 'repeat':
            args.extend(['--base-review', str(parent_review)])
        else:
            args.extend(['--parent-tile', str(row), str(col)])
    record_path = output / 'run.json'
    if not record_path.exists():
        if output.exists():
            output.rename(output.with_name(f'{output.name}-interrupted-{time.time_ns()}'))
        log_path = work / 'logs' / f'{family}-{stage}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(work / 'active-render.json', {'family': family, 'stage': stage, 'log': str(log_path)})
        with log_path.open('ab') as log:
            subprocess.run(args, cwd=ROOT, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    record = read(record_path)
    if (not upstream_proof(record, checkpoint, plan_hash, launcher_hash) or record['gen1_line'] != stages
            or stage_for(record) != (stage, family) or record['target_sha256'] != expected_target
            or file_sha256(Path(record['target'])) != expected_target):
        raise ValueError(f'PhotoQuilt pin or native target differs for {family} {stage}')
    return record_path


def encode_family(family, stages, records, reviews, output, species, checkpoint, plan_hash, quality, speed):
    roots = [read_run(path, species) for path in records]
    repeat = reviews[-1]
    proof = read(repeat)
    review_source = roots[-1][0]
    if (Path(proof['run']) != records[-1] or proof['run_sha256'] != roots[-1][2]
            or proof['mosaic_sha256'] != review_source['mosaic_sha256']):
        raise ValueError(f'Repeat review differs from {family} native output')
    with TemporaryDirectory(dir=output.parent, prefix=f'.photoquilt-pack-{family}-') as temporary:
        scratch = Path(temporary)
        overlay = scratch / 'overlay'
        entry, count = stage_run(roots[0], roots[1:], overlay, tile_quality=quality, tile_speed=speed,
                                 repeat_review=(repeat, proof, file_sha256(repeat)))
        manifest = load_manifest(overlay, entry)
        by_species = {node['species']: node for node in manifest['nodes'].values()}
        if count != len(stages) * GRID ** 2 or by_species.keys() != set(stages):
            raise ValueError(f'Unexpected native node or tile count for {family}')
        for index, name in enumerate(stages):
            node = by_species[name]
            if (node['width'], node['height'], node['grid'], node['tile_species']) != (
                    8192, 8192, GRID, stages[index - 1]):
                raise ValueError(f'Packed PhotoQuilt geometry or evolution species differs for {family} {name}')
        if manifest['repeat']['from_node'] != by_species[stages[0]]['id']:
            raise ValueError(f'Expected {family} base view to reopen its own terminal stage')
        project = scratch / 'pack'
        pack_proof = install_cycle(project, overlay, entry, manifest)
        files = {file.relative_to(project).as_posix(): file_sha256(file)
                 for file in project.rglob('*') if file.is_file()}
        audit_dir = project / 'native-records'
        audit_dir.mkdir()
        for index, path in enumerate(records):
            shutil.copy2(path, audit_dir / f'{index}.json')
        atomic_json(project / 'receipt.json', {
            'family': family, 'line': stages, 'model_sha256': checkpoint['sha256'],
            'plan_sha256': plan_hash, 'entry': entry, 'tiles': count, 'display_quality': quality,
            'nodes': {name: node['id'] for name, node in by_species.items()}, 'packs': pack_proof,
            'native_records': [item[2] for item in roots], 'reviews': [file_sha256(path) for path in reviews],
            'files': files,
        })
        project.rename(output / family)


def completed_family(path, stages, plan_hash, checkpoint):
    receipt = read(path / 'receipt.json')
    if (receipt['line'] != stages or receipt['plan_sha256'] != plan_hash
            or receipt['model_sha256'] != checkpoint['sha256'] or receipt['tiles'] != len(stages) * GRID ** 2
            or not receipt['files'] or any(file_sha256(path / name) != digest for name, digest in receipt['files'].items())):
        raise ValueError(f'Previously packed family no longer matches its proof: {path}')
    return receipt


def render(plan_path, model, corpus, scratch, output, work, quality, speed, families):
    plan, species = check_plan(plan_path)
    model, checkpoint = verify_model(model, plan)
    plan_hash, launcher_hash = file_sha256(plan_path), file_sha256(LAUNCHER)
    requested = families or list(plan['paths'])
    if set(requested) - plan['paths'].keys() or len(requested) != len(set(requested)):
        raise ValueError('Choose distinct terminal species in the Gen I render plan')
    destinations = (scratch, output, work)
    if any(left.is_relative_to(right) for i, left in enumerate(destinations)
           for j, right in enumerate(destinations) if i != j):
        raise ValueError('Choose separate renderer scratch, pack, and audit directories')
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    descriptions = {name: prompt for row in plan['prompts'].values() for name, prompt in row['species'].items()}
    reviewer = None

    def load_reviewer():
        nonlocal reviewer
        if reviewer is None:
            reviewer = ClipReviewer(corpus, 2, device='cuda', descriptions=descriptions)
        return reviewer

    completed = {}
    pending = None
    with (work / 'render.lock').open('a') as lock, ThreadPoolExecutor(max_workers=1) as encoder:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def finish_pending(item):
            if item is None:
                return
            future, family, native = item
            future.result()
            completed[family] = completed_family(output / family, plan['paths'][family], plan_hash, checkpoint)
            # Native stitched PNGs are temporary. The verified browser packs, crop pixels, and exact run records are retained.
            shutil.rmtree(native)
            atomic_json(work / 'render-progress.json', {'status': 'running', 'families': list(completed),
                         'mosaics': sum(len(item['line']) for item in completed.values())})
            print(f'Packed {family} ({len(completed)}/{len(requested)})', flush=True)

        for family in requested:
            stages = plan['paths'][family]
            if (output / family).is_dir():
                completed[family] = completed_family(output / family, stages, plan_hash, checkpoint)
                continue
            native = scratch / family
            reservation = native / '.photoquilt-gen1.json'
            identity = {'path': family, 'plan_sha256': plan_hash, 'model_sha256': checkpoint['sha256']}
            if native.exists():
                if not reservation.is_file() or read(reservation) != identity:
                    raise ValueError(f'Native scratch directory is already in use: {native}')
            else:
                native.mkdir()
                atomic_json(reservation, identity)
            stages_to_render = ['parent', 'sample', 'repeat'] if len(stages) == 3 else ['parent', 'repeat']
            records, reviews = [], []
            for stage in stages_to_render:
                record = render_node(plan_path, family, stages, stage, model, checkpoint, native, work,
                                     plan_hash, launcher_hash, parent_review=reviews[-1] if reviews else None)
                records.append(record)
                reviews.append(review_record(record, work / 'reviews', load_reviewer))
            finish_pending(pending)
            pending = (encoder.submit(encode_family, family, stages, records, reviews, output, species,
                                      checkpoint, plan_hash, quality, speed), family, native)
        finish_pending(pending)
    result = {'status': 'complete', 'checkpoint': checkpoint, 'plan_sha256': plan_hash,
              'families': list(completed), 'mosaics': sum(len(item['line']) for item in completed.values()),
              'tiles': sum(item['tiles'] for item in completed.values()), 'packs': str(output)}
    atomic_json(work / 'render-progress.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default=RUN / 'release-input/plan.json', type=Path)
    for argument in ('model', 'corpus', 'scratch', 'output', 'work'):
        parser.add_argument(f'--{argument}', required=True, type=Path)
    parser.add_argument('--quality', default=12, type=int, choices=range(1, 101), metavar='1–100')
    parser.add_argument('--speed', default=6, type=int, choices=range(11), metavar='0–10')
    parser.add_argument('--family', action='append')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    print(json.dumps(render(args.plan.resolve(), args.model.resolve(), args.corpus.resolve(), args.scratch.resolve(),
                            args.output.resolve(), args.work.resolve(), args.quality, args.speed, args.family)))


if __name__ == '__main__':
    main()
