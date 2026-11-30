from scripts import stage_photoquilt_gen1 as stage


def test_catalog_keeps_each_branch_and_uses_vaporeon_for_direct_eevee():
    names = ['eevee', 'vaporeon', 'jolteon', 'flareon', 'ditto']
    catalog = {
        'species': [{'name': name, 'eligible': name != 'ditto'} for name in names],
        'gallery': [{'species': 'eevee', 'method': 'photoquilt'}],
        'generated_views': {'eevee': {
            'photoquilt': {'root_species': 'old-cycle', 'node_id': 'root'},
            'guided': {'root_species': 'vaporeon', 'node_id': 'root-3-4'},
        }},
    }
    branches = {
        name: {'entry': {'species': name, 'method': 'photoquilt'},
               'nodes': {'eevee': f'root-0-{i}', name: 'root'}}
        for i, name in enumerate(['jolteon', 'vaporeon', 'flareon'])
    }
    comparison = [{'species': 'vaporeon', 'method': 'guided'}]
    current = stage.merge_catalog(catalog, comparison, branches)
    assert current['generated_views']['eevee'] == {
        'photoquilt': {'root_species': 'vaporeon', 'node_id': 'root-0-1'},
        'guided': {'root_species': 'vaporeon', 'node_id': 'root-3-4'},
    }
    assert {entry['species'] for entry in current['gallery'] if entry['method'] == 'photoquilt'} == {
        'jolteon', 'vaporeon', 'flareon',
    }
    assert set(current['generated_views']) == {'eevee'}
    assert 'ditto' not in current['generated_views']


def test_preserved_comparison_previews_must_match_original_bytes(tmp_path):
    import hashlib
    import pytest

    original, overlay = tmp_path / 'original', tmp_path / 'overlay'
    for folder, payload in ((original, b'original'), (overlay, b'changed')):
        folder.mkdir()
        (folder / 'preview.avif').write_bytes(payload)
    receipt = [{'relative_path': 'preview.avif', 'sha256': hashlib.sha256(b'original').hexdigest(), 'bytes': 8}]
    with pytest.raises(ValueError, match='Fixed legacy asset changed'):
        stage.verify_fixed_legacy_assets(original, overlay, receipt)
