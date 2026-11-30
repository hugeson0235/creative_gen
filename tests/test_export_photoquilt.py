import hashlib
import json

import pytest
from PIL import Image

from scripts.export_photoquilt import export_photoquilt


@pytest.fixture
def comparison(tmp_path):
    catalog = tmp_path / 'catalog.json'
    existing = {'species': 'charizard', 'method': 'guided', 'manifest': 'existing.json'}
    catalog.write_text(json.dumps({
        'schema_version': 1,
        'species': [{'name': 'charizard', 'predecessor': 'charmeleon'},
                    {'name': 'charmeleon', 'predecessor': 'charmander'}],
        'gallery': [existing],
    }))
    colors = ['red', 'green', 'blue', 'yellow']
    mosaic = Image.new('RGB', (1024, 1024))
    for index, color in enumerate(colors):
        mosaic.paste(Image.new('RGB', (512, 512), color), (index % 2 * 512, index // 2 * 512))
    mosaic.save(tmp_path / 'mosaic.png')
    Image.new('RGB', (512, 512), 'orange').save(tmp_path / 'target.png')
    run = tmp_path / 'run.json'
    run.write_text(json.dumps({
        'species': 'charizard', 'tile_species': 'charmeleon',
        'mosaic': 'mosaic.png', 'target': 'target.png', 'tile_size': 512,
        'upstream_commit': 'a' * 40,
        'command': ['python', 'run_sd21_mosaic.py', '--width', '1024', '--height', '1024'],
    }))
    return catalog, run, existing, colors


def test_export_preserves_catalog_and_crops_stitched_tiles_in_row_order(tmp_path, comparison):
    catalog, run, existing, colors = comparison
    output = tmp_path / 'candidate'
    original = catalog.read_bytes()
    result = export_photoquilt(catalog, [run], output)
    staged = json.loads((output / 'catalog.json').read_bytes())
    assert catalog.read_bytes() == original
    assert staged['gallery'][0] == existing
    assert result['tiles'] == 4
    entry = staged['gallery'][1]
    assert entry['method'] == 'photoquilt'
    manifest_path = output / entry['manifest']
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    assert entry['manifest_sha256'] == hashlib.sha256(manifest_raw).hexdigest()
    assert len(manifest['run_hash']) == 64
    assert manifest['provenance']['upstream_commit'] == 'a' * 40
    assert 'adapter' not in manifest['provenance']
    node = manifest['nodes']['root']
    assert (node['grid'], node['width'], node['height']) == (2, 1024, 1024)
    for index, tile in enumerate(node['tiles']):
        assert (tile['row'], tile['col'], tile['child_id']) == (index // 2, index % 2, None)
        source = Image.new('RGB', (512, 512), colors[index]).tobytes()
        assert tile['source_pixels_sha256'] == hashlib.sha256(source).hexdigest()
        tile_path = manifest_path.parent / tile['image']
        assert tile['image_sha256'] == hashlib.sha256(tile_path.read_bytes()).hexdigest()
        with Image.open(tile_path) as image:
            assert image.format == 'AVIF' and image.size == (512, 512)
    assert (output / entry['preview']).exists()
    with pytest.raises(FileExistsError):
        export_photoquilt(catalog, [run], output)


@pytest.mark.parametrize('dense', [False, True])
def test_replace_updates_only_requested_rows_and_publishes_model_binding(tmp_path, comparison, dense):
    catalog, run, guided, _ = comparison
    stock = {'species': 'charizard', 'method': 'photoquilt', 'manifest': 'old-charizard.json'}
    other = {'species': 'venusaur', 'method': 'photoquilt', 'manifest': 'old-venusaur.json'}
    data = json.loads(catalog.read_bytes())
    data['species'].append({'name': 'venusaur', 'predecessor': 'ivysaur'})
    data['gallery'] = [stock, guided, other]
    catalog.write_text(json.dumps(data))
    original = catalog.read_bytes()
    record = json.loads(run.read_bytes())
    public_model = {'sha256': 'b' * 64}
    if dense:
        public_model.update(kind='full_unet_checkpoint', cumulative_steps=65536)
    record['adapter'] = {**public_model, 'path': '/project/private/weights.safetensors'}
    record['parameters'] = {'model': 'Manojb/stable-diffusion-2-base', 'model_revision': 'c' * 40}
    record['reference_pipeline'] = {
        'model': 'Manojb/stable-diffusion-2-1-base', 'revision': 'd' * 40,
        'path': '/project/private/reference-cache',
    }
    run.write_text(json.dumps(record))
    output = tmp_path / 'updated'

    with pytest.raises(ValueError, match='already exists'):
        export_photoquilt(catalog, [run], output)

    export_photoquilt(catalog, [run], output, replace=True)
    assert catalog.read_bytes() == original
    gallery = json.loads((output / 'catalog.json').read_bytes())['gallery']
    assert gallery[1:] == [guided, other]
    replacement = gallery[0]
    assert replacement['manifest'] == 'gallery/charizard/photoquilt/manifest.json'
    manifest_raw = (output / replacement['manifest']).read_bytes()
    assert replacement['manifest_sha256'] == hashlib.sha256(manifest_raw).hexdigest()
    provenance = json.loads(manifest_raw)['provenance']
    assert provenance['adapter'] == public_model
    assert provenance['reference_pipeline'] == {
        'model': 'Manojb/stable-diffusion-2-1-base', 'revision': 'd' * 40,
    }
    assert provenance['parameters']['model'] == 'Manojb/stable-diffusion-2-base'
    assert provenance['parameters']['model_revision'] == 'c' * 40
    assert b'/project/private' not in manifest_raw


def test_export_rejects_partial_grid_before_publishing(tmp_path, comparison):
    catalog, run, _, _ = comparison
    Image.new('RGB', (1024, 1025), 'red').save(tmp_path / 'mosaic.png')
    output = tmp_path / 'candidate'
    with pytest.raises(ValueError, match='complete square grid'):
        export_photoquilt(catalog, [run], output)
    assert not output.exists()


def test_compact_display_encoding_keeps_native_tile_resolution(tmp_path, comparison):
    catalog, run, _, _ = comparison
    output = tmp_path / 'compact'
    export_photoquilt(catalog, [run], output, tile_quality=24, tile_speed=4)
    manifest_path = output / 'gallery/charizard/photoquilt/manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest['provenance']['display_tile_quality'] == 24
    assert manifest['provenance']['display_tile_speed'] == 4
    tile = manifest['nodes']['root']['tiles'][0]
    with Image.open(manifest_path.parent / tile['image']) as image:
        assert image.format == 'AVIF' and image.size == (512, 512)


def test_child_uses_exact_official_parent_crop(tmp_path, comparison):
    catalog, run, _, colors = comparison
    child_target = tmp_path / 'child-target.png'
    child_mosaic = tmp_path / 'child-mosaic.png'
    Image.new('RGB', (512, 512), colors[1]).save(child_target)
    Image.new('RGB', (512, 512), 'orange').save(child_mosaic)
    child_record = json.loads(run.read_bytes())
    child_record.update(species='charmeleon', tile_species='charmander', parent_species='charizard',
                        parent_tile=[0, 1], mosaic=child_mosaic.name, target=child_target.name)
    child = tmp_path / 'child.json'
    child.write_text(json.dumps(child_record))
    output = tmp_path / 'candidate'
    result = export_photoquilt(catalog, [run], output, child_paths=[child])
    assert (result['tiles'], result['children']) == (5, 1)
    manifest = json.loads((output / 'gallery/charizard/photoquilt/manifest.json').read_bytes())
    nodes = manifest['nodes']
    assert nodes['root']['tiles'][1]['child_id'] == 'root-0-1'
    linked = nodes['root-0-1']
    assert (linked['parent_id'], linked['parent_tile'], linked['tile_species']) == ('root', [0, 1], 'charmander')

    Image.new('RGB', (512, 512), 'purple').save(child_target)
    rejected = tmp_path / 'rejected'
    with pytest.raises(ValueError, match='Child target pixels differ'):
        export_photoquilt(catalog, [run], rejected, child_paths=[child])
    assert not rejected.exists()


@pytest.fixture
def base_comparison(tmp_path, comparison):
    catalog, root_path, _, colors = comparison
    data = json.loads(catalog.read_bytes())
    data['species'].append({'name': 'charmander', 'predecessor': None})
    catalog.write_text(json.dumps(data))
    adapter = {'sha256': 'b' * 64}
    root = json.loads(root_path.read_bytes())
    root.update(adapter=adapter, mosaic_sha256=hashlib.sha256((tmp_path / root['mosaic']).read_bytes()).hexdigest())
    root_path.write_text(json.dumps(root))
    child_path = tmp_path / 'child.json'
    child = {
        **root, 'species': 'charmeleon', 'tile_species': 'charmander', 'parent_species': 'charizard',
        'parent_tile': [0, 1], 'parent_mosaic_sha256': root['mosaic_sha256'],
        'mosaic': 'child-mosaic.png', 'target': 'child-target.png',
    }
    Image.new('RGB', (512, 512), colors[1]).save(tmp_path / child['target'])
    Image.new('RGB', (512, 512), 'orange').save(tmp_path / child['mosaic'])
    child['mosaic_sha256'] = hashlib.sha256((tmp_path / child['mosaic']).read_bytes()).hexdigest()
    child_path.write_text(json.dumps(child))
    base_path = tmp_path / 'base.json'
    base = {
        **child, 'species': 'charmander', 'tile_species': 'charizard', 'root_species': 'charizard',
        'parent_species': 'charmeleon', 'parent_node_id': 'root-0-1', 'parent_tile': [0, 0],
        'parent_mosaic_sha256': child['mosaic_sha256'], 'parent_review_sha256': 'c' * 64,
        'parent_run_sha256': hashlib.sha256(child_path.read_bytes()).hexdigest(),
        'parent_tile_rgb_sha256': hashlib.sha256(Image.new('RGB', (512, 512), 'orange').tobytes()).hexdigest(),
        'mosaic': 'base-mosaic.png', 'target': child['mosaic'],
    }
    Image.new('RGB', (512, 512), 'purple').save(tmp_path / base['mosaic'])
    base['mosaic_sha256'] = hashlib.sha256((tmp_path / base['mosaic']).read_bytes()).hexdigest()
    base_path.write_text(json.dumps(base))
    return catalog, root_path, child_path, base_path, base


def test_base_mosaic_can_use_final_species_tiles(tmp_path, base_comparison):
    catalog, root, child, base, _ = base_comparison
    output = tmp_path / 'candidate'
    result = export_photoquilt(catalog, [root], output, child_paths=[base, child])
    assert (result['tiles'], result['children']) == (6, 2)
    manifest = json.loads((output / 'gallery/charizard/photoquilt/manifest.json').read_bytes())
    middle, first_stage = (manifest['nodes'][key] for key in ('root-0-1', 'root-0-1-0-0'))
    assert middle['tiles'][0]['child_id'] == first_stage['id']
    assert (first_stage['species'], first_stage['tile_species'], first_stage['parent_id']) == (
        'charmander', 'charizard', middle['id'],
    )
    assert manifest['provenance']['children'][first_stage['id']]['source_run_sha256'] == hashlib.sha256(base.read_bytes()).hexdigest()


def test_repeat_binds_only_a_reviewed_native_tile_to_its_canonical_root(tmp_path, base_comparison):
    catalog, root, child, base_path, base = base_comparison
    review = tmp_path / 'selected-repeat.json'
    repeat = Image.new('RGB', (512, 512), 'purple')
    crop = tmp_path / 'repeat.png'
    repeat.save(crop)
    receipt = {
        'species': 'charmander', 'tile_species': 'charizard', 'adapter_sha256': 'b' * 64,
        'run_sha256': hashlib.sha256(base_path.read_bytes()).hexdigest(),
        'mosaic_sha256': base['mosaic_sha256'], 'repeat_tile': [0, 0], 'repeat_crop': str(crop),
        'repeat_crop_sha256': hashlib.sha256(crop.read_bytes()).hexdigest(),
        'repeat_crop_rgb_sha256': hashlib.sha256(repeat.tobytes()).hexdigest(),
    }
    review.write_text(json.dumps(receipt))
    output = tmp_path / 'cycles'
    export_photoquilt(catalog, [root], output, child_paths=[base_path, child], repeat_paths=[review])
    manifest = json.loads((output / 'gallery/charizard/photoquilt/manifest.json').read_bytes())
    assert manifest['repeat'] == {'from_node': 'root-0-1-0-0', 'tile': [0, 0], 'to_node': 'root'}
    assert manifest['nodes']['root-0-1-0-0']['tiles'][0]['child_id'] is None
    assert manifest['provenance']['repeat_review_sha256'] == hashlib.sha256(review.read_bytes()).hexdigest()

    receipt['repeat_crop_rgb_sha256'] = 'f' * 64
    review.write_text(json.dumps(receipt))
    bad_output = tmp_path / 'bad-cycles'
    with pytest.raises(ValueError, match='reviewed repeat crop'):
        export_photoquilt(catalog, [root], bad_output, child_paths=[child, base_path], repeat_paths=[review])
    assert not bad_output.exists()


def test_two_stage_repeat_binds_first_child_to_root(tmp_path, base_comparison):
    catalog_path, root_path, child_path, _, _ = base_comparison
    catalog = json.loads(catalog_path.read_bytes())
    catalog['species'][1]['predecessor'] = None
    catalog_path.write_text(json.dumps(catalog))
    child = json.loads(child_path.read_bytes())
    with Image.open(tmp_path / child['target']) as target:
        target_hash = hashlib.sha256(target.tobytes()).hexdigest()
    child.update(cycle_length=2, root_species='charizard', tile_species='charizard',
                 parent_node_id='root', parent_run_sha256=hashlib.sha256(root_path.read_bytes()).hexdigest(),
                 parent_review_sha256='c' * 64, parent_tile_rgb_sha256=target_hash)
    child_path.write_text(json.dumps(child))
    crop_path = tmp_path / child['mosaic']
    with Image.open(crop_path) as crop:
        crop_hash = hashlib.sha256(crop.tobytes()).hexdigest()
    review = tmp_path / 'selected-repeat.json'
    review.write_text(json.dumps({
        'species': 'charmeleon', 'tile_species': 'charizard', 'adapter_sha256': 'b' * 64,
        'run_sha256': hashlib.sha256(child_path.read_bytes()).hexdigest(),
        'mosaic_sha256': child['mosaic_sha256'], 'repeat_tile': [0, 0], 'repeat_crop': str(crop_path),
        'repeat_crop_sha256': hashlib.sha256(crop_path.read_bytes()).hexdigest(), 'repeat_crop_rgb_sha256': crop_hash,
    }))
    output = tmp_path / 'two-stage-site'
    export_photoquilt(catalog_path, [root_path], output, child_paths=[child_path], repeat_paths=[review])
    manifest = json.loads((output / 'gallery/charizard/photoquilt/manifest.json').read_bytes())
    assert manifest['repeat'] == {'from_node': 'root-0-1', 'tile': [0, 0], 'to_node': 'root'}
    assert manifest['nodes']['root-0-1']['species'] == 'charmeleon'
    assert manifest['nodes']['root-0-1']['tile_species'] == 'charizard'


@pytest.mark.parametrize('field,value,match', [
    ('parent_run_sha256', 'd' * 64, 'parent run'),
    ('parent_tile_rgb_sha256', 'd' * 64, 'parent tile pixels'),
    ('tile_species', 'charmeleon', 'final species'),
])
def test_base_export_rejects_invalid_parent_binding(tmp_path, base_comparison, field, value, match):
    catalog, root, child, base_path, base = base_comparison
    base[field] = value
    base_path.write_text(json.dumps(base))
    output = tmp_path / 'candidate'
    with pytest.raises(ValueError, match=match):
        export_photoquilt(catalog, [root], output, child_paths=[child, base_path])
    assert not output.exists()
