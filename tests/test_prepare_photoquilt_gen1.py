from scripts import prepare_photoquilt_gen1


def test_catalog_uses_gen1_ancestry_and_preserves_available_method_views():
    current = {
        'schema_version': 1,
        'species': [
            {'name': 'pikachu', 'evolution_chain': ['pichu', 'pikachu'], 'predecessor': 'pichu'},
            {'name': 'pichu'},
        ],
        'coverage': {'additional_ancestors': ['pichu'], 'species_count': 4},
        'gallery': [{'species': 'raichu', 'method': 'guided'}, {'species': 'pichu', 'method': 'guided'}],
        'generated_views': {
            'pikachu': {'guided': {'root_species': 'raichu', 'node_id': 'root-1-2'}},
            'pichu': {'guided': {'root_species': 'pichu'}},
        },
    }
    index = {
        'species': [
            {'species_id': 25, 'species': 'pikachu', 'types': ['electric'], 'display_name': 'Pikachu', 'eligible': True},
            {'species_id': 26, 'species': 'raichu', 'types': ['electric'], 'display_name': 'Raichu', 'eligible': True},
            {'species_id': 151, 'species': 'mew', 'types': ['psychic'], 'display_name': 'Mew', 'eligible': False},
        ],
        'paths': [['pikachu', 'raichu']],
    }
    result = prepare_photoquilt_gen1.gen1_catalog(current, index)
    assert [row['name'] for row in result['species']] == ['pikachu', 'raichu', 'mew']
    assert [row['predecessor'] for row in result['species']] == [None, 'pikachu', None]
    assert [row['evolution_chain'] for row in result['species']] == [['pikachu'], ['pikachu', 'raichu'], ['mew']]
    assert result['coverage'] == {'additional_ancestors': [], 'species_count': 3}
    assert result['gallery'] == [{'species': 'raichu', 'method': 'guided'}]
    assert result['generated_views'] == {'pikachu': current['generated_views']['pikachu']}


def test_water_target_keeps_the_native_lakeshore_scene():
    metadata = [
        {'file_name': 'forest.webp', 'background_key': 'forest', 'source_family': 'official-artwork', 'subject_fraction': .78},
        {'file_name': 'water.webp', 'background_key': 'lake', 'source_family': 'home', 'subject_fraction': .6},
    ]
    result = prepare_photoquilt_gen1.choose_composite(metadata, 'water')
    assert result['file_name'] == 'water.webp'
