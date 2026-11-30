import numpy as np
from PIL import Image
import pytest

from scripts.review_photoquilt_cycles import rank_identity, rank_repeat, stage_for


def test_gen1_reviewer_recognizes_two_stage_repeat_and_rejects_wrong_stage():
    record = {'gen1_line': ['eevee', 'vaporeon'], 'species': 'vaporeon', 'tile_species': 'eevee', 'tile_size': 512}
    assert stage_for(record) == ('parent', 'vaporeon')
    repeat = {**record, 'species': 'eevee', 'tile_species': 'vaporeon', 'root_species': 'vaporeon', 'cycle_length': 2}
    assert stage_for(repeat) == ('repeat', 'vaporeon')
    with pytest.raises(ValueError, match='expected'):
        stage_for({**repeat, 'tile_species': 'flareon'})


def test_identity_prefers_distinct_target_over_shared_family_resemblance():
    image = np.array([[.70, .69, .68], [.66, .41, .43], [.66, .41, .43]])
    text = np.array([[.25, .28, .25], [.26, .16, .20], [.26, .16, .20]])

    ranked = rank_identity(image, text, target=0, texture=np.array([.1, .1, .1]))

    assert [row['index'] for row in ranked] == [1, 2, 0]
    assert ranked[0]['image_margin'] == .23
    assert ranked[-1]['text_margin'] == -.03


def test_identity_penalizes_flat_borders_without_rewarding_excess_texture():
    image = np.array([[.70, .50, .50], [.70, .50, .50], [.70, .50, .50]])
    text = np.array([[.30, .20, .20], [.30, .20, .20], [.30, .20, .20]])

    ranked = rank_identity(image, text, target=0, texture=np.array([.0, .06, .6]))

    assert [row['index'] for row in ranked] == [1, 2, 0]
    assert ranked[0]['score'] == ranked[1]['score']


def test_repeat_distinguishes_color_layout_even_with_near_equal_clip_features():
    canonical = Image.new('RGB', (512, 512), 'red')
    close = Image.new('RGB', (512, 512), (230, 15, 10))
    far = Image.new('RGB', (512, 512), 'blue')

    ranked = rank_repeat([far, close, canonical], canonical, np.array([.90, .65, .65]))

    assert [row['index'] for row in ranked] == [2, 1, 0]
    assert ranked[0]['rgb_mae'] == 0.0
    assert ranked[1]['rgb_mae'] > 0.0
