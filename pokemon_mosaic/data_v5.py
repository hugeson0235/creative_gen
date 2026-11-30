"""Extend the contextual v3 corpus with audited Gen 8 and Gen 9 Pokémon poses."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .contextual import FEATURES_V3
from .data_v2 import RAW_ROOT, REVISION, _decode, _download, _json, _png, _sha, _write, fit_rgba
from .data_v3 import (
    BACKGROUND_KEYS, SUBJECT_FRACTIONS, _background, _local, composite_context,
    contextual_caption, validate_dataset as validate_base,
)

GAMES = {
    8: ('generation-viii', {'sword-shield', 'brilliant-diamond-shining-pearl', 'legends-arceus'}),
    9: ('generation-ix', {'scarlet-violet', 'legends-za', 'champions'}),
}
VIEW_COUNTS = {'front': 4, 'back': 2}


def inspect_render(raw: bytes, frame: int = 0) -> Image.Image:
    """Decode one native frame and reject tiny sprites padded to a large canvas."""
    with Image.open(io.BytesIO(raw)) as source:
        if source.format != 'WEBP' or source.size != (512, 512):
            raise ValueError('Expected a native 512×512 WebP render')
        if type(frame) is not int or not 0 <= frame < source.n_frames:
            raise ValueError('Frame index is outside the pinned animation')
        source.seek(frame)
        render = source.convert('RGBA')
    alpha = render.getchannel('A')
    bounds = alpha.getbbox()
    if alpha.getextrema() != (0, 255) or bounds is None:
        raise ValueError('The selected foreground must have transparent and fully opaque pixels')
    left, top, right, bottom = bounds
    lengths = sorted((right - left, bottom - top))
    if min(left, top) < 1 or max(right, bottom) > 511 or lengths[0] < 100 or lengths[1] < 240:
        raise ValueError('Native foreground is too small or touches the frame boundary')
    return render


def _source_path(entry: dict) -> str:
    generation = entry.get('generation')
    if type(generation) is not int or generation not in GAMES:
        raise ValueError('Unsupported game generation')
    folder, games = GAMES[generation]
    game, view, number = entry.get('game'), entry.get('view'), entry.get('id')
    if game not in games or view not in VIEW_COUNTS or type(number) is not int or number < 1:
        raise ValueError('Invalid canonical render source')
    direction = 'back/' if view == 'back' else ''
    return f'sprites/pokemon/versions/{folder}/{game}/{direction}{number}.webp'


def _pose_keys(render: Image.Image) -> set[str]:
    fitted = fit_rgba(render, size=128)
    # Renders with different transparent frame padding or horizontal flips repeat a pose.
    return {_sha(image.tobytes()) for image in (fitted, ImageOps.mirror(fitted))}


def _fetch_render(entry: dict, name: str, cache: Path) -> tuple[dict, bytes, Image.Image]:
    relative = _source_path(entry)
    url = f'{RAW_ROOT}/{relative}'
    size_hash = entry.get('sha256')
    if not isinstance(size_hash, str) or not re.fullmatch(r'[a-f0-9]{64}', size_hash):
        raise ValueError('Native render requires a pinned SHA-256 hash')
    game, view, number = entry['game'], entry['view'], entry['id']
    cached = cache / f'{game}-{view}-{number}.webp'
    raw = cached.read_bytes() if cached.exists() else _download(url, cached)
    if _sha(raw) != size_hash:
        raise ValueError(f'Native render hash mismatch for {relative}')
    frame = entry.get('frame', 0)
    image = inspect_render(raw, frame)
    family = f'gen{entry["generation"]}-{game}-{view}'
    return {
        'species': name, 'pokemon_id': number, 'source_family': family,
        'source_url': url, 'source_revision': REVISION, 'source_sha256': size_hash,
        'source_file': f'source/{family}/{number}.webp', 'source_generation': entry['generation'],
        'source_frame': frame, 'source_game': game, 'source_view': view,
        'source_size': list(image.size), 'source_alpha_extrema': list(image.getchannel('A').getextrema()),
        'source_native_alpha_bbox': list(image.getchannel('A').getbbox()),
    }, raw, image


def _write_render(output: Path, record: dict, raw: bytes, render: Image.Image,
                  backgrounds: list[dict], photos: dict, *, start: int, size: int) -> list[dict]:
    _write(output / record['source_file'], raw)
    name, family, view = (record[k] for k in ('species', 'source_family', 'source_view'))
    features = FEATURES_V3[name]
    rows = []
    for offset in range(VIEW_COUNTS[view]):
        bg = backgrounds[(start + offset) % len(backgrounds)]
        fraction = SUBJECT_FRACTIONS[(start + offset) % len(SUBJECT_FRACTIONS)]
        key = f'{name}-{family}-{bg["key"]}-{fraction * 100:.0f}'
        composite, mask, placement = composite_context(
            render, photos[bg['key']], subject_fraction=fraction, key=key, size=size,
        )
        image_file, mask_file = f'images/{key}.png', f'masks/{key}.png'
        image_bytes, mask_bytes = _png(composite), _png(mask)
        _write(output / image_file, image_bytes)
        _write(output / mask_file, mask_bytes)
        description = bg['description']
        caption = (contextual_caption(name, features, description) if view == 'front' else
                   f'Full body {name}, Pokemon, viewed from behind, in {description}, natural colors.')
        rows.append({
            **record, **placement, 'file_name': image_file, 'text': caption, 'caption': caption,
            'depiction_style': f'three-dimensional character render, {view} view',
            'diagnostic_features': features,
            'background_key': bg['key'], 'background_description': description,
            'background_source_file': bg['source_file'], 'background_source_sha256': bg['sha256'],
            'background_source_page_revision': bg['source_page_revision'],
            'prepared_sha256': _sha(image_bytes), 'foreground_mask_file_name': mask_file,
            'foreground_mask_sha256': _sha(mask_bytes), 'width': size, 'height': size,
        })
    return rows


def prepare_dataset(base: Path, output: Path, recipe: dict, *, cache: Path) -> dict:
    """Validate originals, then stage and publish a self-contained combined dataset."""
    if recipe.get('schema_version') != 1 or recipe.get('source_revision', REVISION) != REVISION:
        raise ValueError('Unsupported Gen 8/9 source recipe or revision')
    sources = recipe.get('sources')
    if not isinstance(sources, list) or not sources:
        raise ValueError('Source recipe must specify at least one render')
    base, output, cache = Path(base), Path(output), Path(cache)
    if output.exists() or output.resolve().is_relative_to(base.resolve()):
        raise ValueError('Output must be a new dataset outside the base dataset')
    base_report = validate_base(base)
    names = {r['pokemon_id']: r['species'] for r in base_report['source_records']}
    paths = [_source_path(entry) for entry in sources]
    if len(paths) != len(set(paths)):
        raise ValueError('Source recipe contains duplicate game paths')
    if any(entry['id'] not in names for entry in sources):
        raise ValueError('Numeric ID is outside the base gallery species')
    sources = sorted(sources, key=lambda r: (r['id'], r['generation'], r['game'], r['view'] != 'front'))
    backs = Counter(r['id'] for r in sources if r['view'] == 'back')
    if max(backs.values(), default=0) > 1:
        raise ValueError('The source recipe permits only one rear render per species')
    with ThreadPoolExecutor(max_workers=6) as executor:
        renders = list(executor.map(lambda r: _fetch_render(r, names[r['id']], cache), sources))
    seen_poses = {number: set() for number in names}
    for record in base_report['source_records']:
        image = _decode(_local(base, record['source_file']).read_bytes(), record['source_family'])
        seen_poses[record['pokemon_id']].update(_pose_keys(image))
    for record, _, image in renders:
        seen = seen_poses[record['pokemon_id']]
        keys = _pose_keys(image)
        if seen.intersection(keys):
            raise ValueError(f'Recipe repeats a duplicate depiction for {record["species"]}')
        seen.update(keys)

    backgrounds = sorted(base_report['background_records'], key=lambda r: BACKGROUND_KEYS.index(r['key']))
    photos = {row['key']: _background({**row, 'raw': _local(base, row['source_file']).read_bytes()})
              for row in backgrounds}
    old_rows = (base / 'metadata.jsonl').read_bytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        shutil.copytree(base, stage)
        variants = []
        start = 0
        with ThreadPoolExecutor(max_workers=6) as executor:
            jobs = []
            for record, raw, image in renders:
                jobs.append(executor.submit(
                    _write_render, stage, record, raw, image, backgrounds, photos,
                    start=start, size=base_report['size'],
                ))
                start += VIEW_COUNTS[record['source_view']]
            for job in jobs:
                variants.extend(job.result())
        metadata = old_rows + ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                                      for row in variants).encode()
        _write(stage / 'metadata.jsonl', metadata)
        added_records = [record for record, _, _ in renders]
        source_records = base_report['source_records'] + added_records
        rows = [json.loads(line) for line in old_rows.splitlines()] + variants
        report = {
            **base_report, 'schema_version': 5, 'metadata_sha256': _sha(metadata),
            'base_metadata_sha256': _sha(old_rows), 'base_prepared_variants': base_report['prepared_variants'],
            'supplemental_prepared_variants': len(variants), 'supplemental_source_images': len(added_records),
            'prepared_variants': len(rows), 'source_images': len(source_records), 'source_records': source_records,
            'source_generation_counts': dict(Counter(str(r['source_generation']) for r in added_records)),
            'source_view_counts': dict(Counter(r['source_view'] for r in added_records)),
            'source_family_counts': dict(Counter(r['source_family'] for r in source_records)),
            'counts': dict(Counter(r['species'] for r in rows)),
            'background_counts': dict(Counter(r['background_key'] for r in rows)),
            'subject_fraction_counts': dict(Counter(str(r['subject_fraction']) for r in rows)),
            'depiction_note': ('All v3 examples and source bytes are preserved. The supplement uses '
                               'selected full-color game render frames and native alpha on the same '
                               'photographs. Composites and flip variants are augmentation.'),
            'visual_origin': ('Pinned native-alpha PokeAPI depictions and native 512×512 Gen 8/9 game '
                              'renders composited onto six licensed photographs.'),
        }
        _write(stage / 'provenance.json', _json(report))
        validate_dataset(stage)
        stage.rename(output)
    return report


def validate_dataset(output: Path) -> dict:
    output = Path(output)
    report = json.loads((output / 'provenance.json').read_text())
    metadata = (output / 'metadata.jsonl').read_bytes()
    rows = metadata.splitlines(keepends=True)
    original = b''.join(rows[:report['base_prepared_variants']])
    if (_sha(metadata) != report['metadata_sha256'] or _sha(original) != report['base_metadata_sha256']
            or len(rows) != report['prepared_variants'] or report['schema_version'] != 5):
        raise ValueError('Combined dataset manifest or legacy prefix hash mismatch')
    for record in report['background_records']:
        if _sha(_local(output, record['source_file']).read_bytes()) != record['sha256']:
            raise ValueError('Dataset background source hash mismatch')
        if 'license_snapshot_file' in record:
            raw = _local(output, record['license_snapshot_file']).read_bytes()
            if _sha(raw) != record['license_snapshot_sha256']:
                raise ValueError('Dataset background license snapshot hash mismatch')
    for record in report['source_records']:
        raw = _local(output, record['source_file']).read_bytes()
        if _sha(raw) != record['source_sha256']:
            raise ValueError(f'Dataset source hash mismatch for {record["source_file"]}')
        if 'source_generation' in record:
            image = inspect_render(raw, record['source_frame'])
            if list(image.getchannel('A').getbbox()) != record['source_native_alpha_bbox']:
                raise ValueError('Native foreground bounds differ from dataset manifest')
    seen_files = set()
    for line in rows:
        row = json.loads(line)
        for field, hash_field, mode in (
            ('file_name', 'prepared_sha256', 'RGB'),
            ('foreground_mask_file_name', 'foreground_mask_sha256', 'L'),
        ):
            file = row[field]
            raw = _local(output, file).read_bytes()
            if file in seen_files or _sha(raw) != row[hash_field]:
                raise ValueError(f'Duplicate dataset path or file hash mismatch for {file}')
            seen_files.add(file)
            with Image.open(io.BytesIO(raw)) as image:
                if image.mode != mode or image.size != (report['size'], report['size']):
                    raise ValueError(f'Invalid dataset dimensions or mode for {file}')
                if mode == 'L' and (list(image.getbbox() or ()) != row['foreground_bbox']
                                    or image.getextrema()[0] != 0):
                    raise ValueError(f'Invalid foreground mask for {file}')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('data/pokemon-v3'))
    parser.add_argument('--output', type=Path, default=Path('data/pokemon-v5'))
    parser.add_argument('--cache', type=Path, default=Path('data/.gen89-cache'))
    parser.add_argument('--recipe', type=Path, default=Path('recipes/depictions-v5-gen89.json'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    report = (validate_dataset(args.output) if args.verify_only else
              prepare_dataset(args.base, args.output, json.loads(args.recipe.read_text()), cache=args.cache))
    print(json.dumps({key: report[key] for key in (
        'source_images', 'supplemental_source_images', 'source_generation_counts', 'source_view_counts',
        'prepared_variants', 'supplemental_prepared_variants', 'metadata_sha256',
    )}, indent=2))


if __name__ == '__main__':
    main()
