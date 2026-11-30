import hashlib
import io
import json

from PIL import Image, ImageDraw
import pytest

from pokemon_mosaic.data_v3 import prepare_sources
from pokemon_mosaic.data_v5 import inspect_render, prepare_dataset, validate_dataset
from tests.test_data_v3 import background_fixture, catalog_fixture, source_fixture


def render(size=(512, 512), bounds=(112, 82, 402, 430), *, palette='#67a883'):
    image = Image.new('RGBA', size)
    ImageDraw.Draw(image).ellipse(bounds, fill=palette)
    out = io.BytesIO()
    image.save(out, 'WEBP', lossless=True)
    return out.getvalue()


def test_source_quality_checks_actual_foreground_instead_of_canvas():
    good = inspect_render(render())
    assert good.size == (512, 512)
    assert good.getchannel('A').getbbox() == (112, 82, 403, 431)

    with pytest.raises(ValueError, match='foreground'):
        inspect_render(render(bounds=(200, 200, 239, 239)))
    with pytest.raises(ValueError, match='foreground'):
        inspect_render(render(bounds=(0, 82, 402, 430)))
    with pytest.raises(ValueError, match='512'):
        inspect_render(render(size=(128, 128), bounds=(12, 20, 110, 120)))


def test_preparation_keeps_legacy_rows_and_pins_distinct_generation_renders(tmp_path):
    base, output, cache = (tmp_path / part for part in ('base', 'output', 'cache'))
    prepare_sources(source_fixture(), background_fixture(), base, catalog_fixture(),
                    license_bytes=b'fixture license', size=32)
    sources = [
        (8, 'brilliant-diamond-shining-pearl', 'front', render()),
        (9, 'scarlet-violet', 'back', render(bounds=(96, 175, 420, 360), palette='#477b51')),
    ]
    records = []
    cache.mkdir()
    for generation, game, view, raw in sources:
        (cache / f'{game}-{view}-1.webp').write_bytes(raw)
        records.append({'id': 1, 'generation': generation, 'game': game, 'view': view,
                        'sha256': hashlib.sha256(raw).hexdigest()})
    recipe = {'schema_version': 1, 'sources': records}
    report = prepare_dataset(base, output, recipe, cache=cache)
    old = (base / 'metadata.jsonl').read_bytes()
    new = (output / 'metadata.jsonl').read_bytes()

    assert new.startswith(old)
    assert report['base_prepared_variants'] == 1296
    assert report['supplemental_prepared_variants'] == 6
    assert report['source_generation_counts'] == {'8': 1, '9': 1}
    old_rows = [json.loads(line) for line in old.splitlines()]
    new_rows = [json.loads(line) for line in new[len(old):].splitlines()]
    assert len({row['background_key'] for row in new_rows[:4]}) == 4
    assert len({row['subject_fraction'] for row in new_rows[:4]}) == 2
    assert 'viewed from behind' in new_rows[-1]['text']
    assert new_rows[-1]['source_sha256'] == records[-1]['sha256']
    assert 'generation-ix/scarlet-violet/back/1.webp' in new_rows[-1]['source_url']
    assert (output / old_rows[0]['file_name']).read_bytes() == (base / old_rows[0]['file_name']).read_bytes()
    assert validate_dataset(output)['prepared_variants'] == 1302

    (output / new_rows[-1]['foreground_mask_file_name']).write_bytes(b'damaged-mask')
    with pytest.raises(ValueError, match='hash'):
        validate_dataset(output)


def test_prepare_rejects_duplicate_views_and_mismatched_hash_before_publication(tmp_path):
    base, cache = tmp_path / 'base', tmp_path / 'cache'
    prepare_sources(source_fixture(), background_fixture(), base, catalog_fixture(),
                    license_bytes=b'fixture license', size=32)
    cache.mkdir()
    raw = render()
    digest = hashlib.sha256(raw).hexdigest()
    for game in ('sword-shield', 'scarlet-violet'):
        (cache / f'{game}-front-1.webp').write_bytes(raw)
    recipe = {'schema_version': 1, 'sources': [
        {'id': 1, 'generation': 8, 'game': 'sword-shield', 'view': 'front', 'sha256': digest},
        {'id': 1, 'generation': 9, 'game': 'scarlet-violet', 'view': 'front', 'sha256': digest},
    ]}
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='duplicate'):
        prepare_dataset(base, output, recipe, cache=cache)
    assert not (output / 'metadata.jsonl').exists()

    recipe['sources'] = [{**recipe['sources'][0], 'sha256': '0' * 64}]
    with pytest.raises(ValueError, match='hash'):
        prepare_dataset(base, output, recipe, cache=cache)
    assert not (output / 'metadata.jsonl').exists()
