import hashlib
import json

from PIL import Image
import pytest

from scripts.stage_photoquilt_cycles import stage_groups, validate_cycle


def test_stage_groups_require_native_third_stage_for_every_catalog_line():
    snapshot = {
        'completed_roots': [{'key': 'venusaur'}, {'key': 'charizard'}],
        'completed_children': [{'key': 'charizard-child-2-15'}, {'key': 'venusaur-child-7-11'}],
        'completed_grandchildren': [
            {'key': 'venusaur-child-7-11-child-13-5'},
            {'key': 'charizard-child-2-15-child-3-7'},
        ],
        'status': 'complete',
    }
    groups = stage_groups(snapshot, {'venusaur', 'charizard'})
    assert tuple(row['key'] for row in groups['charizard'].values()) == (
        'charizard', 'charizard-child-2-15', 'charizard-child-2-15-child-3-7',
    )

    snapshot['completed_grandchildren'].pop()
    with pytest.raises(ValueError, match='charizard'):
        stage_groups(snapshot, {'venusaur', 'charizard'})


def test_stage_groups_reject_a_third_stage_under_another_ordinary_edge():
    snapshot = {
        'completed_roots': [{'key': 'charizard'}],
        'completed_children': [{'key': 'charizard-child-2-15'}],
        'completed_grandchildren': [{'key': 'charizard-child-3-15-child-3-7'}],
        'status': 'running',
    }
    with pytest.raises(ValueError, match='parent'):
        stage_groups(snapshot, {'charizard'})


def test_candidate_receipt_follows_two_native_crops_then_the_repeat(tmp_path):
    crop = Image.new('RGB', (512, 512), 'blue')
    path = tmp_path / 'crop.png'
    crop.save(path)

    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    pixels = sha(crop.tobytes())
    adapter = {'sha256': 'a' * 64}
    provenance = {
        'implementation': 'photoquilt', 'upstream_commit': 'e' * 40, 'native_tile_size': 512,
        'parameters': {}, 'reference_pipeline': {}, 'adapter': adapter,
        'source_target_sha256': 'b' * 64, 'source_run_sha256': 'c' * 64, 'source_mosaic_sha256': 'd' * 64,
        'display_tile_quality': 10, 'display_link_tile_quality': 20, 'display_tile_speed': 6,
    }
    settings = dict(provenance)
    root_id, middle_id, base_id = 'root', 'root-2-5', 'root-2-5-7-9'
    middle_run = dict(provenance, source_run_sha256='1' * 64)
    base_run = dict(provenance, source_run_sha256='2' * 64)
    provenance['children'] = {middle_id: middle_run, base_id: base_run}
    group, nodes, receipts = {}, {}, []
    for depth, (node_id, species, tiles, kind, coordinate, child, binding, key) in enumerate((
        (root_id, 'charizard', 'charmeleon', 'parent', [2, 5], middle_id, provenance, 'charizard'),
        (middle_id, 'charmeleon', 'charmander', 'sample', [7, 9], base_id, middle_run, 'charizard-child-2-5'),
        (base_id, 'charmander', 'charizard', 'repeat', [6, 1], None, base_run, 'charizard-child-2-5-child-7-9'),
    )):
        review = {
            'species': species, 'tile_species': tiles, 'adapter_sha256': adapter['sha256'],
            'run_sha256': binding['source_run_sha256'], 'mosaic_sha256': binding['source_mosaic_sha256'],
            f'{kind}_tile': coordinate, f'{kind}_crop': path.name,
            f'{kind}_crop_sha256': sha(path.read_bytes()), f'{kind}_crop_rgb_sha256': pixels,
        }
        receipt = tmp_path / f'selected-{kind}.json'
        receipt.write_text(json.dumps(review))
        receipts.append(receipt)
        group[depth] = {'key': key, 'run_sha256': review['run_sha256'], 'mosaic_sha256': review['mosaic_sha256']}
        parent_id = (None, root_id, middle_id)[depth]
        parent_tile = (None, [2, 5], [7, 9])[depth]
        nodes[node_id] = {
            'id': node_id, 'species': species, 'tile_species': tiles, 'parent_id': parent_id,
            'parent_tile': parent_tile, 'grid': 16, 'width': 8192, 'height': 8192,
            'tiles': [
                {'row': row, 'col': col, 'image': f'nodes/{node_id}/tiles/{row}_{col}.avif',
                 'child_id': child if [row, col] == coordinate else None,
                 'source_pixels_sha256': pixels, 'image_sha256': 'f' * 64}
                for row in range(16) for col in range(16)
            ],
        }
    base_run.update(parent_run_sha256=middle_run['source_run_sha256'],
                    parent_mosaic_sha256=middle_run['source_mosaic_sha256'],
                    parent_review_sha256=sha(receipts[1].read_bytes()), parent_tile_rgb_sha256=pixels)
    provenance['repeat_review_sha256'] = sha(receipts[-1].read_bytes())
    manifest = {
        'schema_version': 1, 'species': 'charizard', 'method': 'photoquilt', 'complete': True,
        'root_id': root_id, 'nodes': nodes, 'provenance': provenance,
        'run_hash': sha(json.dumps(provenance, separators=(',', ':')).encode()),
        'repeat': {'from_node': base_id, 'tile': [6, 1], 'to_node': root_id},
    }
    line = ('charmander', 'charmeleon', 'charizard')
    result = validate_cycle(manifest, group, line, receipts, adapter['sha256'], settings)
    assert result['repeat'] == {'from_node': 'root-2-5-7-9', 'tile': [6, 1], 'to_node': 'root'}
    assert result['nodes']['charmeleon']['selected_tile'] == [7, 9]

    manifest['repeat']['tile'] = [6, 2]
    with pytest.raises(ValueError, match='Broken repeat'):
        validate_cycle(manifest, group, line, receipts, adapter['sha256'], settings)
