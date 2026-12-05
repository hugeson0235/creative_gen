import hashlib

from PIL import Image
import pytest

from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, file_sha256
from scripts.render_photoquilt_prompt_gallery import choose_links, verify_generated_target


def test_prompt_target_binds_source_text_seed_and_pixels(tmp_path):
    image = Image.new('RGB', (512, 512), 'orange')
    path = tmp_path / 'charizard.png'
    image.save(path)
    target = {
        'source': 'text-to-image', 'model': MODEL_ID, 'model_revision': MODEL_REVISION,
        'unet_sha256': 'a' * 64, 'prompt': 'Charizard on orange sandstone', 'seed': 15,
        'path': str(path), 'sha256': file_sha256(path), 'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
    }
    verify_generated_target('charizard', target, 'a' * 64)
    with pytest.raises(ValueError, match='charizard'):
        verify_generated_target('charizard', {**target, 'mask_path': 'source-artwork.png'}, 'a' * 64)
    with pytest.raises(ValueError, match='charizard'):
        verify_generated_target('charizard', {**target, 'model_revision': 'wrong'}, 'a' * 64)
    with pytest.raises(ValueError, match='charizard'):
        verify_generated_target('charizard', {**target, 'rgb_sha256': 'b' * 64}, 'a' * 64)


def test_choose_links_needs_only_the_generated_mosaics(tmp_path):
    records = []
    for index, background in enumerate(('red', 'blue')):
        mosaic = Image.new('RGB', (512, 512), background)
        other = ('blue', 'red')[index]
        mosaic.paste(other, (96, 64, 128, 96))
        path = tmp_path / f'{index}.png'
        mosaic.save(path)
        records.append({'mosaic': str(path)})
    assert choose_links(records) == [[2, 3], [2, 3]]
