"""Prepare default PokéAPI artwork for the evolution paths selected by a recipe."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image

from .contextual import FEATURES_V3
from .data_v2 import FAMILIES, STYLES, _decode, _download, _json, _sha, _write, fit_rgba
from .data_v3 import BACKGROUND_KEYS, SUBJECT_FRACTIONS, _background, _local, composite_context


SIZE = 512
DATA_TABLES = (
    'pokemon_species.csv', 'pokemon.csv', 'pokemon_species_names.csv',
    'pokemon_types.csv', 'type_names.csv',
)
RECIPE = Path('recipes/depictions-full-artwork.json')
GEN1_SCOPE = 'gen1-two-or-three-stage'
GEN1_INDEX = 'gen1-species-paths.json'
RAW = 'https://raw.githubusercontent.com/PokeAPI'
TREE_API = 'https://api.github.com/repos/PokeAPI/sprites/git/trees'
SPRITES = 'sprites/pokemon/other'


def canonical_paths(parents: dict[int, int | None], *, lengths: tuple[int, ...] = (3,)) -> list[tuple[int, ...]]:
    """Select complete root-to-leaf paths of the requested lengths."""
    ancestry = {}
    for species_id in parents:
        path = []
        current = species_id
        while current is not None:
            if current in path or current not in parents:
                raise ValueError(f'Invalid evolution ancestry for species {species_id}')
            path.append(current)
            current = parents[current]
        ancestry[species_id] = tuple(reversed(path))
    leaves = parents.keys() - set(parents.values())
    return sorted(ancestry[leaf] for leaf in leaves if len(ancestry[leaf]) in lengths)


def gen1_paths(species_rows: list[dict]) -> list[tuple[int, ...]]:
    """Select two- and three-stage paths after removing later generations."""
    parents = {
        int(row['id']): int(row['evolves_from_species_id'] or '0')
        for row in species_rows if row['generation_id'] == '1'
    }
    return canonical_paths(
        {number: parent if parent in parents else None for number, parent in parents.items()},
        lengths=(2, 3),
    )


def normalize_depiction(raw: bytes, family: str) -> tuple[Image.Image, Image.Image]:
    """Return the decoded source and its complete native alpha fitted to 512px."""
    if family not in FAMILIES:
        raise ValueError(f'Unsupported source family {family}')
    if family != 'dream-world':
        with Image.open(io.BytesIO(raw)) as source:
            if source.format != 'PNG' or source.n_frames != 1:
                raise ValueError('Expected one static PNG source image')
    source = _decode(raw, family)
    return source, fit_rgba(source, size=SIZE)


def _git_sha(kind: str, raw: bytes) -> str:
    return hashlib.sha1(f'{kind} {len(raw)}\0'.encode() + raw).hexdigest()


def _tree(raw: bytes, expected: str) -> dict[str, str]:
    index = json.loads(raw)
    entries = index['tree']
    encoded = b''.join(
        f'{item["mode"].lstrip("0")} {item["path"]}\0'.encode() + bytes.fromhex(item['sha'])
        for item in entries
    )
    if index['truncated'] or index['sha'] != expected or _git_sha('tree', encoded) != expected:
        raise ValueError('Source directory Git tree does not match the pinned revision')
    return {item['path']: item['sha'] for item in entries if item['type'] == 'blob'}


def _fetch(cache: Path, relative: str, url: str) -> bytes:
    path = cache / relative
    return path.read_bytes() if path.exists() else _download(url, path)


def _hashed(raw: bytes, digest: str, name: str) -> bytes:
    if _sha(raw) != digest:
        raise ValueError(f'SHA-256 mismatch for {name}')
    return raw


def _tables_and_trees(evidence: Path, recipe: dict, *, cache: Path | None = None) -> tuple[dict, dict]:
    def read(relative: str, url: str) -> bytes:
        if cache is None:
            return _local(evidence, relative).read_bytes()
        raw = _fetch(cache, relative, url)
        _write(evidence / relative, raw)
        return raw

    data_root = f'{RAW}/pokeapi/{recipe["data_revision"]}/data/v2/csv'
    tables = {}
    for name in DATA_TABLES:
        raw = read(name, f'{data_root}/{name}')
        tables[name] = list(csv.DictReader(io.StringIO(
            _hashed(raw, recipe['data_sha256'][name], name).decode('utf8')
        )))
    trees = {}
    for family in FAMILIES:
        expected = recipe['sprites_root_trees'][family]
        trees[family] = _tree(read(f'{family}-tree.json', f'{TREE_API}/{expected}'), expected)
    return tables, trees


def _select(tables: dict, scope: str | None = None) -> tuple[dict[int, dict], list[tuple[int, ...]]]:
    species_rows = tables['pokemon_species.csv']
    if scope == GEN1_SCOPE:
        paths = gen1_paths(species_rows)
    else:
        parents = {
            int(row['id']): int(row['evolves_from_species_id']) if row['evolves_from_species_id'] else None
            for row in species_rows
        }
        paths = canonical_paths(parents)
    return _species_records(tables, {number for path in paths for number in path}), paths


def _species_records(tables: dict, selected: set[int]) -> dict[int, dict]:
    species = {int(row['id']): row for row in tables['pokemon_species.csv']}
    defaults = {}
    for row in tables['pokemon.csv']:
        species_id = int(row['species_id'])
        if row['is_default'] == '1':
            if species_id in defaults:
                raise ValueError(f'Multiple default Pokémon for species {species_id}')
            defaults[species_id] = row
    names = {int(row['pokemon_species_id']): row['name'] for row in tables['pokemon_species_names.csv']
             if row['local_language_id'] == '9'}
    types = {int(row['type_id']): row['name'].lower() for row in tables['type_names.csv']
             if row['local_language_id'] == '9'}
    typing = defaultdict(dict)
    for row in tables['pokemon_types.csv']:
        typing[int(row['pokemon_id'])][int(row['slot'])] = types[int(row['type_id'])]
    records = {}
    for species_id in sorted(selected):
        row, default = species[species_id], defaults[species_id]
        pokemon_id = int(default['id'])
        records[species_id] = {
            'species_id': species_id, 'species': row['identifier'], 'display_name': names[species_id],
            'pokemon_id': pokemon_id, 'default_pokemon': default['identifier'],
            'evolution_chain_id': int(row['evolution_chain_id']), 'generation': int(row['generation_id']),
            'is_baby': row['is_baby'] == '1', 'types': [name for _, name in sorted(typing[pokemon_id].items())],
        }
    return records


def gen1_index(tables: dict, recipe: dict) -> dict:
    """Bind all original Pokédex entries to their eligible generation paths."""
    species_rows = tables['pokemon_species.csv']
    paths = gen1_paths(species_rows)
    eligible = {number for path in paths for number in path}
    species = _species_records(tables, {int(row['id']) for row in species_rows if row['generation_id'] == '1'})
    return {
        'schema_version': 1,
        'generation': 1,
        'data_revision': recipe['data_revision'],
        'sprites_revision': recipe['sprites_revision'],
        'species': [{**entry, 'eligible': number in eligible} for number, entry in species.items()],
        'paths': [[species[number]['species'] for number in path] for path in paths],
    }


def _index_assets(species: dict[int, dict], trees: dict, revision: str) -> tuple[list[dict], list[dict]]:
    assets, gaps = [], []
    for entry in species.values():
        for family in FAMILIES:
            extension = 'svg' if family == 'dream-world' else 'png'
            name = f'{entry["pokemon_id"]}.{extension}'
            path = f'{family}/{name}'
            record = {**entry, 'source_family': family, 'source_file': f'source/{path}',
                      'source_url': f'{RAW}/sprites/{revision}/{SPRITES}/{path}',
                      'source_revision': revision}
            if name in trees[family]:
                assets.append({**record, 'source_git_blob_sha1': trees[family][name]})
            else:
                gaps.append({**record, 'reason': 'absent from pinned default asset directory'})
    return assets, gaps


def _coverage(species: dict[int, dict], paths: list[tuple[int, ...]],
              assets: list[dict], gaps: list[dict], scope: str | None) -> dict:
    three_stage_paths = [path for path in paths if len(path) == 3]
    roots = {path[0] for path in three_stage_paths}
    coverage = {
        'species_count': len(species), 'species_records': list(species.values()),
        'three_stage_path_count': len(three_stage_paths),
        'three_stage_paths': [list(path) for path in three_stage_paths],
        'three_stage_root_count': len(roots),
        'baby_root_count': sum(species[root]['is_baby'] for root in roots),
        'source_images': len(assets), 'source_gaps': gaps,
        'source_family_counts': dict(Counter(row['source_family'] for row in assets)),
        'source_gap_counts': dict(Counter(row['source_family'] for row in gaps)),
    }
    if scope == GEN1_SCOPE:
        coverage.update(evolution_path_count=len(paths), evolution_paths=[list(path) for path in paths],
                        evolution_root_count=len({path[0] for path in paths}),
                        two_stage_path_count=len(paths) - len(three_stage_paths))
    return coverage


def _backgrounds(base: Path, stage: Path) -> tuple[list[dict], list[Image.Image]]:
    background_records = json.loads((base / 'provenance.json').read_bytes())['background_records']
    if Counter(row['key'] for row in background_records) != Counter(BACKGROUND_KEYS):
        raise ValueError('The six versioned contextual photographs are required')
    records = sorted(background_records, key=lambda row: BACKGROUND_KEYS.index(row['key']))
    photos = []
    for record in records:
        source = _local(base, record['source_file']).read_bytes()
        snapshot = _local(base, record['license_snapshot_file']).read_bytes()
        photos.append(_background({**record, 'raw': source, 'license_snapshot_raw': snapshot}))
        _write(stage / record['source_file'], source)
        _write(stage / record['license_snapshot_file'], snapshot)
    return records, photos


def _encode(image: Image.Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    options = {'lossless': True, 'method': 0} if image_format == 'WEBP' else {'compress_level': 4}
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


def _caption(record: dict, description: str) -> str:
    name = record['species']
    features = FEATURES_V3.get(name)
    if features is None:
        features = f'a {"/".join(record["types"])}-type Pokemon'
    return f'Full body {name}, Pokemon, {features}, in {description}, natural colors.'


def _prepare_asset(stage: Path, cache: Path, record: dict, backgrounds: list[dict],
                   photos: list[Image.Image], variants: int) -> tuple[dict, list[dict]]:
    relative = record['source_file'].replace('source/', 'sprites/', 1)
    raw = _fetch(cache, relative, record['source_url'])
    if _git_sha('blob', raw) != record['source_git_blob_sha1']:
        raise ValueError(f'Source Git blob mismatch for {relative}')
    family = record['source_family']
    original, alpha = normalize_depiction(raw, family)
    name = f'{record["species"]}-{family}'
    alpha_file = f'alpha/{name}.png'
    alpha_bytes = _encode(alpha, 'PNG')
    _write(stage / record['source_file'], raw)
    _write(stage / alpha_file, alpha_bytes)
    record = {
        **record, 'source_sha256': _sha(raw), 'decoded_source_size': list(original.size),
        'decoded_source_alpha_bbox': list(original.getchannel('A').getbbox()),
        'normalized_alpha_file': alpha_file, 'normalized_alpha_sha256': _sha(alpha_bytes),
        'normalized_alpha_bbox': list(alpha.getchannel('A').getbbox()),
    }
    rows = []
    start = (record['species_id'] + FAMILIES.index(family)) % len(backgrounds)
    for offset in range(variants):
        index = (start + offset * 2 + offset // 3) % len(backgrounds)
        background = backgrounds[index]
        fraction = SUBJECT_FRACTIONS[(record['species_id'] + offset) % len(SUBJECT_FRACTIONS)]
        key = f'{name}-{background["key"]}-{round(fraction * 100)}'
        image, mask, placement = composite_context(alpha, photos[index], subject_fraction=fraction,
                                                   key=key, size=SIZE)
        image_file, mask_file = f'images/{key}.webp', f'masks/{key}.png'
        image_bytes, mask_bytes = _encode(image, 'WEBP'), _encode(mask, 'PNG')
        _write(stage / image_file, image_bytes)
        _write(stage / mask_file, mask_bytes)
        caption = _caption(record, background['description'])
        rows.append({
            **record, **placement, 'file_name': image_file, 'text': caption, 'caption': caption,
            'depiction_style': STYLES[family], 'background_key': background['key'],
            'background_source_sha256': background['sha256'], 'prepared_sha256': _sha(image_bytes),
            'foreground_mask_file_name': mask_file, 'foreground_mask_sha256': _sha(mask_bytes),
            'width': SIZE, 'height': SIZE,
        })
    return record, rows


def _validate_recipe(recipe: dict) -> None:
    revisions = [recipe['data_revision'], recipe['sprites_revision'], *recipe['sprites_root_trees'].values()]
    if (recipe['schema_version'] != 1 or any(not re.fullmatch(r'[a-f0-9]{40}', value) for value in revisions)
            or set(recipe['sprites_root_trees']) != set(FAMILIES)
            or set(recipe['data_sha256']) != set(DATA_TABLES)
            or recipe.get('scope') not in (None, GEN1_SCOPE)
            or type(recipe['variants_per_depiction']) is not int
            or not 1 <= recipe['variants_per_depiction'] <= len(BACKGROUND_KEYS)):
        raise ValueError('Unsupported pinned artwork recipe')


def prepare_dataset(output: Path, base: Path, cache: Path, recipe: dict, *, workers: int = 6) -> dict:
    """Build a self-contained dataset and publish it after offline verification."""
    _validate_recipe(recipe)
    output = Path(output)
    if output.exists():
        raise ValueError(f'Output path already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        _write(stage / 'recipe.json', _json(recipe))
        tables, trees = _tables_and_trees(stage / 'evidence', recipe, cache=cache)
        scope = recipe.get('scope')
        species, paths = _select(tables, scope)
        revision = recipe['sprites_revision']
        assets, gaps = _index_assets(species, trees, revision)
        if {row['species_id'] for row in assets} != species.keys():
            raise ValueError('At least one selected species lacks all approved source files')
        if scope == GEN1_SCOPE:
            if gaps:
                raise ValueError('The Gen I paths require complete coverage of all three approved artwork sources')
            _write(stage / GEN1_INDEX, _json(gen1_index(tables, recipe)))
        license_url = f'{RAW}/sprites/{revision}/LICENCE.txt'
        license_bytes = _fetch(cache, 'LICENCE.txt', license_url)
        _write(stage / 'source/LICENCE.txt', _hashed(license_bytes, recipe['sprites_license_sha256'], license_url))
        backgrounds, photos = _backgrounds(base, stage)
        print(f'Preparing {len(assets)} assets for {len(species)} species', flush=True)
        source_records, rows = [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(lambda row: _prepare_asset(stage, cache, row, backgrounds, photos,
                                                           recipe['variants_per_depiction']), assets)
            for source, composites in results:
                source_records.append(source)
                rows.extend(composites)
                if len(source_records) % 100 == 0:
                    print(f'Prepared {len(source_records)}/{len(assets)} assets', flush=True)
        metadata = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n' for row in rows).encode()
        _write(stage / 'metadata.jsonl', metadata)
        report = {
            **_coverage(species, paths, assets, gaps, scope),
            'schema_version': 1, 'size': SIZE, 'data_species_count': len(tables['pokemon_species.csv']),
            'data_revision': recipe['data_revision'], 'source_revision': revision,
            'source_repository': 'https://github.com/PokeAPI/sprites',
            'selection': ('Complete three-stage root-to-leaf paths in the species graph, including babies. '
                          'Species-level paths can include edges whose game mechanics require a regional form. '
                          'Each depiction uses the default Pokémon, in its standard non-shiny colors.'),
            'source_records': source_records, 'background_records': backgrounds, 'prepared_variants': len(rows),
            'counts': dict(Counter(row['species'] for row in rows)), 'metadata_sha256': _sha(metadata),
            'composite_encoding': 'lossless WebP RGB', 'foreground_encoding': 'PNG RGBA',
            'mask_encoding': 'PNG L, geometrically transformed native foreground alpha',
            'svg_rasterization': 'CairoSVG, longest viewBox dimension 1024 before alpha fitting to 512',
            'license': {'source_file': 'source/LICENCE.txt', 'source_url': license_url,
                        'sha256': recipe['sprites_license_sha256'],
                        'repository_declared_license': 'CC0-1.0',
                        'artwork_notice': 'All image contents within are Copyright The Pokémon Company.'},
        }
        if scope == GEN1_SCOPE:
            report['selection'] = ('Complete two- and three-stage evolution paths within Gen I. '
                                   'Each depiction uses the default Pokémon in its standard non-shiny colors.')
        _write(stage / 'provenance.json', _json(report))
        validate_dataset(stage)
        stage.rename(output)
    return report


def _verify_image(root: Path, relative: str, digest: str, mode: str, bounds: list[int] | None = None) -> None:
    raw = _hashed(_local(root, relative).read_bytes(), digest, relative)
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode != mode or image.size != (SIZE, SIZE):
            raise ValueError(f'Invalid image mode or dimensions for {relative}')
        if bounds is not None:
            alpha = image.getchannel('A') if mode == 'RGBA' else image
            if list(alpha.getbbox() or ()) != bounds or alpha.getextrema() != (0, 255):
                raise ValueError(f'Invalid foreground alpha for {relative}')


def validate_dataset(root: Path) -> dict:
    """Verify family coverage, original Git blobs, every image, and every alpha mask."""
    recipe = json.loads((root / 'recipe.json').read_bytes())
    _validate_recipe(recipe)
    report = json.loads((root / 'provenance.json').read_bytes())
    metadata = _hashed((root / 'metadata.jsonl').read_bytes(), report['metadata_sha256'], 'metadata.jsonl')
    tables, trees = _tables_and_trees(root / 'evidence', recipe)
    scope = recipe.get('scope')
    species, paths = _select(tables, scope)
    assets, gaps = _index_assets(species, trees, recipe['sprites_revision'])
    coverage = _coverage(species, paths, assets, gaps, scope)
    if any(report[key] != value for key, value in coverage.items()) or len(assets) != len(report['source_records']):
        raise ValueError('Incorrect species, path or source coverage in dataset report')
    if scope == GEN1_SCOPE and (gaps or _local(root, GEN1_INDEX).read_bytes() != _json(gen1_index(tables, recipe))):
        raise ValueError('The Gen I scope requires complete artwork coverage and a matching Pokédex index')
    _hashed(_local(root, 'source/LICENCE.txt').read_bytes(), recipe['sprites_license_sha256'], 'LICENCE.txt')
    backgrounds = {row['key']: row for row in report['background_records']}
    if backgrounds.keys() != set(BACKGROUND_KEYS):
        raise ValueError('Missing contextual backgrounds')
    for row in backgrounds.values():
        for file, digest in [('source_file', 'sha256'), ('license_snapshot_file', 'license_snapshot_sha256')]:
            _hashed(_local(root, row[file]).read_bytes(), row[digest], row[file])
    sources = {}
    for expected, observed in zip(assets, report['source_records']):
        if any(observed.get(key) != value for key, value in expected.items()):
            raise ValueError('Asset does not match the pinned approved source')
        name = observed['source_file']
        raw = _hashed(_local(root, name).read_bytes(), observed['source_sha256'], name)
        if _git_sha('blob', raw) != observed['source_git_blob_sha1']:
            raise ValueError(f'Mismatched source Git blob for {name}')
        _verify_image(root, observed['normalized_alpha_file'], observed['normalized_alpha_sha256'], 'RGBA',
                      observed['normalized_alpha_bbox'])
        sources[name] = observed
    seen_files = set()
    counts = Counter()
    for line in metadata.splitlines():
        row = json.loads(line)
        source = sources[row['source_file']]
        if any(row.get(key) != value for key, value in source.items()):
            raise ValueError('Composite source provenance does not match original depiction')
        if row['background_source_sha256'] != backgrounds[row['background_key']]['sha256']:
            raise ValueError('Composite has an unverified background')
        for field in ('file_name', 'foreground_mask_file_name'):
            if row[field] in seen_files:
                raise ValueError(f'Duplicate prepared asset {row[field]}')
            seen_files.add(row[field])
        _verify_image(root, row['file_name'], row['prepared_sha256'], 'RGB')
        _verify_image(root, row['foreground_mask_file_name'], row['foreground_mask_sha256'], 'L',
                      row['foreground_bbox'])
        counts[row['source_file']] += 1
    if (counts != Counter({name: recipe['variants_per_depiction'] for name in sources})
            or counts.total() != report['prepared_variants']):
        raise ValueError('Prepared variant coverage does not match the recipe')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=Path('data/pokemon-v3'))
    parser.add_argument('--cache', type=Path, default=Path('data/.full-artwork-cache'))
    parser.add_argument('--recipe', type=Path, default=RECIPE)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    report = (validate_dataset(args.output) if args.verify_only else
              prepare_dataset(args.output, args.base, args.cache, json.loads(args.recipe.read_bytes()),
                              workers=args.workers))
    keys = ('species_count', 'three_stage_path_count', 'three_stage_root_count', 'baby_root_count',
            'source_images', 'source_family_counts', 'source_gap_counts', 'prepared_variants', 'metadata_sha256')
    if 'evolution_path_count' in report:
        keys += ('evolution_path_count', 'two_stage_path_count', 'evolution_root_count')
    print(json.dumps({key: report[key] for key in keys}, indent=2))


if __name__ == '__main__':
    main()
