import io

from PIL import Image, ImageDraw
import pytest

from pokemon_mosaic import data_artwork
from pokemon_mosaic.data_artwork import canonical_paths, normalize_depiction


def test_canonical_paths_keep_complete_ancestry_and_exclude_short_siblings():
    parents = {1: None, 2: 1, 3: 2, 4: 2, 5: 1, 6: None, 7: 6, 8: 7, 9: 8}
    assert canonical_paths(parents) == [(1, 2, 3), (1, 2, 4)]


def test_gen1_paths_keep_gen1_leaves_and_shared_stages():
    # Two Gen I branches share a base. Later-generation ancestors and
    # descendants must never appear in the selected chains.
    rows = [
        {'id': str(species), 'evolves_from_species_id': str(parent or ''), 'generation_id': str(generation)}
        for species, parent, generation in (
            (1, None, 1), (2, 1, 1), (3, 1, 1), (4, 3, 2),
            (5, 9, 1), (6, 5, 1), (7, 6, 1), (8, None, 1), (9, None, 2),
        )
    ]
    assert data_artwork.gen1_paths(rows) == [(1, 2), (1, 3), (5, 6, 7)]


def test_normalize_depiction_preserves_alpha_and_aspect_ratio():
    image = Image.new('RGBA', (150, 100))
    ImageDraw.Draw(image).rectangle((15, 10, 74, 39), fill=(15, 30, 180, 255))
    raw = io.BytesIO()
    image.save(raw, format='PNG')

    original, result = normalize_depiction(raw.getvalue(), 'home')

    assert original.size == (150, 100)
    assert result.mode == 'RGBA'
    assert result.size == (512, 512)
    assert result.getpixel((256, 256)) == (15, 30, 180, 255)
    assert result.getchannel('A').getbbox() == (51, 154, 460, 358)


def test_normalize_depiction_requires_native_transparency_and_family_format():
    opaque = io.BytesIO()
    Image.new('RGBA', (5, 5), (15, 30, 180, 255)).save(opaque, format='PNG')
    wrong_format = io.BytesIO()
    Image.new('RGBA', (5, 5)).save(wrong_format, format='WEBP')

    with pytest.raises(ValueError, match='native'):
        normalize_depiction(opaque.getvalue(), 'official-artwork')
    with pytest.raises(ValueError, match='PNG'):
        normalize_depiction(wrong_format.getvalue(), 'home')
