import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, file_sha256
from scripts.run_photoquilt import resolve_adapter, resolve_full_model


def completed_adapter(directory):
    directory.mkdir()
    adapter = directory / 'pytorch_lora_weights.safetensors'
    adapter.write_bytes(b'adapter contents')
    record = directory / 'training.json'
    record.write_text(json.dumps({
        'status': 'complete', 'identity': 'a' * 64, 'model': MODEL_ID,
        'revision': MODEL_REVISION, 'adapter_sha256': file_sha256(adapter),
        'completed_steps': 6000, 'cumulative_steps': 24300,
    }))
    return adapter, record


def test_opt_in_uses_bound_completed_adapter(tmp_path):
    adapter, training = completed_adapter(tmp_path / 'new')
    for option in (adapter.parent, adapter):
        selected, provenance = resolve_adapter({}, option)
        assert selected == adapter
        assert provenance['sha256'] == file_sha256(adapter)
        assert provenance['training_record_sha256'] == file_sha256(training)
        assert provenance['cumulative_steps'] == 24300


@pytest.mark.parametrize('field, value', [
    ('status', 'training'), ('revision', 'wrong'), ('adapter_sha256', '0' * 64),
    ('cumulative_steps', 1),
])
def test_opt_in_rejects_unbound_or_unfinished_adapter(tmp_path, field, value):
    adapter, training = completed_adapter(tmp_path / 'new')
    record = json.loads(training.read_bytes())
    record[field] = value
    training.write_text(json.dumps(record))
    with pytest.raises(RuntimeError):
        resolve_adapter({}, adapter)


def test_default_remains_frozen_to_recipe(tmp_path):
    adapter, training = completed_adapter(tmp_path / 'released')
    recipe = {
        'adapter': str(adapter), 'adapter_sha256': file_sha256(adapter),
        'training_record': str(training), 'training_record_sha256': file_sha256(training),
    }
    assert resolve_adapter(recipe)[0] == Path(recipe['adapter'])
    training.write_bytes(training.read_bytes() + b'\n')
    with pytest.raises(RuntimeError, match='selected gallery model'):
        resolve_adapter(recipe)


def test_full_model_requires_a_completed_pristine_dense_checkpoint(tmp_path):
    unet = tmp_path / 'unet'
    unet.mkdir()
    weights = unet / 'diffusion_pytorch_model.safetensors'
    weights.write_bytes(b'dense fixture')
    config = unet / 'config.json'
    config.write_text('{}')
    record = {
        'status': 'complete', 'identity': 'a' * 64, 'model': MODEL_ID,
        'revision': MODEL_REVISION, 'training_method': 'full_unet_finetune',
        'initialization': 'pristine_pretrained', 'completed_steps': 65536,
        'target_steps': 65536, 'unet_sha256': file_sha256(weights),
        'unet_config_sha256': file_sha256(config),
    }
    receipt = tmp_path / 'training.json'
    receipt.write_text(json.dumps(record))
    model, provenance = resolve_full_model(tmp_path)
    assert model == tmp_path
    assert provenance['kind'] == 'full_unet_checkpoint'
    assert provenance['sha256'] == file_sha256(weights)
    assert provenance['cumulative_steps'] == 65536
    extended = {**record, 'target_steps': 100000, 'completed_steps': 100000}
    receipt.write_text(json.dumps(extended))
    assert resolve_full_model(tmp_path, expected_steps=100000)[1]['cumulative_steps'] == 100000
    with pytest.raises(RuntimeError, match='completed pristine'):
        resolve_full_model(tmp_path)
    receipt.write_text(json.dumps({**extended, 'completed_steps': 99999}))
    with pytest.raises(RuntimeError, match='completed pristine'):
        resolve_full_model(tmp_path, expected_steps=100000)
    for key, value in [('completed_steps', 65535), ('initialization', 'adapter'),
                       ('unet_sha256', '0'*64), ('unet_config_sha256', '0'*64)]:
        receipt.write_text(json.dumps({**record, key: value}))
        with pytest.raises(RuntimeError):
            resolve_full_model(tmp_path)


def test_official_runner_loads_sd2_base_pipeline_with_the_trained_unet(tmp_path, monkeypatch):
    import diffusers
    import huggingface_hub
    from safetensors.torch import save_file
    import torch

    from scripts.run_photoquilt import run_node

    base_model = 'Manojb/stable-diffusion-2-base'
    base_revision = '64bf7b4f10eee35494b38d55c06c0c78cf8b44d0'
    checkpoint = tmp_path / 'checkpoint'
    unet_path = checkpoint / 'unet'
    unet_path.mkdir(parents=True)
    trained_unet = torch.nn.Linear(1, 1)
    weights = unet_path / 'diffusion_pytorch_model.safetensors'
    save_file(trained_unet.state_dict(), weights)
    unet_config = unet_path / 'config.json'
    unet_config.write_text('{}')
    (checkpoint / 'training.json').write_text(json.dumps({
        'status': 'complete', 'identity': 'a' * 64, 'model': base_model,
        'revision': base_revision, 'training_method': 'full_unet_finetune',
        'initialization': 'pristine_pretrained', 'completed_steps': 100000, 'target_steps': 100000,
        'unet_sha256': file_sha256(weights), 'unet_config_sha256': file_sha256(unet_config),
        'dataset_metadata_sha256': 'd' * 64, 'config': {'foreground_weight': 12},
    }))
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'species': [
        {'name': 'pikachu', 'predecessor': None}, {'name': 'raichu', 'predecessor': 'pikachu'},
    ]}))
    target = tmp_path / 'target.png'
    Image.new('RGB', (2, 2), 'yellow').save(target)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({
        'profile': 'gen1-photoquilt-100k', 'paths': {'raichu': ['pikachu', 'raichu']},
        'dataset_metadata_sha256': 'd' * 64, 'catalog': str(catalog),
        'prompts': {'raichu': {'species': {'raichu': 'a Raichu', 'pikachu': 'a Pikachu'}}},
        'targets': {'raichu': {'path': str(target), 'sha256': file_sha256(target)}},
    }))

    scheduler = diffusers.DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear')
    scheduler_path = tmp_path / 'scheduler_config.json'
    scheduler.to_json_file(scheduler_path)

    def download(repo_id, filename, *, revision, local_files_only):
        assert (repo_id, filename, revision, local_files_only) == (
            base_model, 'scheduler/scheduler_config.json', base_revision, True,
        )
        return scheduler_path

    def load_unet(cls, directory, *, subfolder, use_safetensors, local_files_only, torch_dtype):
        assert (Path(directory), subfolder, use_safetensors, local_files_only, torch_dtype) == (
            checkpoint, 'unet', True, True, torch.float16,
        )
        return trained_unet

    class DenoisingBoundaryReached(Exception):
        pass

    def stop_before_render(device):
        raise DenoisingBoundaryReached

    def load_pipeline(cls, name, *, revision, variant, use_safetensors, local_files_only, unet, torch_dtype):
        assert (name, revision) == (base_model, base_revision)
        assert (variant, use_safetensors, local_files_only, torch_dtype) == ('fp16', True, True, torch.float16)
        assert unet is trained_unet
        return SimpleNamespace(scheduler=scheduler, to=stop_before_render)

    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    monkeypatch.setattr(diffusers.UNet2DConditionModel, 'from_pretrained', classmethod(load_unet))
    monkeypatch.setattr(diffusers.StableDiffusionPipeline, 'from_pretrained', classmethod(load_pipeline))
    with pytest.raises(DenoisingBoundaryReached):
        run_node('raichu', None, tmp_path / 'output', full_model=checkpoint, gen1_plan=plan)


def test_two_stage_base_matches_reviewed_root_tile(tmp_path, reviewed_base):
    from hashlib import sha256
    from scripts.run_photoquilt import prepare_two_stage_base

    _, _, _, adapter, _ = reviewed_base
    root = tmp_path / 'venusaur' / 'run.json'
    record = json.loads(root.read_text())
    canvas = tmp_path / 'venusaur' / 'mosaic.png'
    from scripts.run_photoquilt import crop_parent_mosaic
    source = crop_parent_mosaic(record, 1, 2)
    selected = tmp_path / 'root-crop.png'
    source.save(selected)
    target = tmp_path / 'target.png'
    target.write_bytes(selected.read_bytes())
    record.update(target=str(target), target_sha256=file_sha256(target))
    root.write_text(json.dumps(record))
    assert record['mosaic'] == str(canvas)
    review = {
        'species': 'venusaur', 'tile_species': 'ivysaur', 'run': str(root), 'run_sha256': file_sha256(root),
        'mosaic_sha256': record['mosaic_sha256'], 'target_sha256': record['target_sha256'], 'adapter_sha256': adapter,
        'parent_tile': [1, 2], 'parent_crop': str(selected), 'parent_crop_sha256': file_sha256(selected),
        'parent_crop_rgb_sha256': sha256(source.tobytes()).hexdigest(),
    }
    path = tmp_path / 'selected-parent.json'
    path.write_text(json.dumps(review))
    result = prepare_two_stage_base('venusaur', 'ivysaur', tmp_path, path, adapter)
    species, tile_species, output, pixels, parent = result
    assert (species, tile_species) == ('ivysaur', 'venusaur')
    assert output == tmp_path / 'venusaur-child-1-2' and pixels.tobytes() == source.tobytes()
    assert (parent['cycle_length'], parent['parent_node_id'], parent['parent_tile']) == (2, 'root', [1, 2])
    path.write_text(json.dumps({**review, 'parent_crop_rgb_sha256': '0' * 64}))
    with pytest.raises(RuntimeError, match='reviewed parent tile'):
        prepare_two_stage_base('venusaur', 'ivysaur', tmp_path, path, adapter)


@pytest.fixture
def reviewed_base(tmp_path):
    from hashlib import sha256

    adapter = 'a' * 64
    root = tmp_path / 'venusaur'
    root.mkdir()
    child = tmp_path / 'venusaur-child-1-2'
    child.mkdir()
    crop = Image.new('RGB', (512, 512), 'green')
    record = child / 'run.json'
    target = child / 'parent-tile.png'
    target_image = Image.new('RGB', (512, 512), 'blue')
    target_image.save(target)
    root_mosaic = root / 'mosaic.png'
    mosaic = child / 'mosaic.png'
    canvas = Image.new('RGB', (8192, 8192), 'red')
    canvas.paste(target_image, (2 * 512, 512))
    canvas.save(root_mosaic)
    canvas.paste(crop, (4 * 512, 3 * 512))
    canvas.save(mosaic)
    root_record = {
        'species': 'venusaur', 'tile_species': 'ivysaur', 'tile_size': 512,
        'mosaic': str(root_mosaic), 'mosaic_sha256': file_sha256(root_mosaic),
        'adapter': {'sha256': adapter},
    }
    (root / 'run.json').write_text(json.dumps(root_record))
    parent = {
        'species': 'ivysaur', 'tile_species': 'bulbasaur', 'tile_size': 512,
        'parent_species': 'venusaur', 'parent_tile': [1, 2],
        'parent_mosaic_sha256': root_record['mosaic_sha256'],
        'mosaic': str(mosaic), 'mosaic_sha256': file_sha256(mosaic),
        'target': str(target), 'target_sha256': file_sha256(target),
        'adapter': {'sha256': adapter},
    }
    record.write_text(json.dumps(parent))
    crop_path = tmp_path / 'sample-3-4.png'
    crop.save(crop_path)
    review = {
        'species': parent['species'], 'tile_species': parent['tile_species'],
        'run': str(record), 'run_sha256': file_sha256(record),
        'mosaic_sha256': parent['mosaic_sha256'], 'target_sha256': parent['target_sha256'],
        'adapter_sha256': adapter, 'sample_tile': [3, 4], 'sample_crop': str(crop_path),
        'sample_crop_sha256': file_sha256(crop_path),
        'sample_crop_rgb_sha256': sha256(crop.tobytes()).hexdigest(),
    }
    review_path = tmp_path / 'selected-sample.json'
    review_path.write_text(json.dumps(review))
    predecessors = {'venusaur': 'ivysaur', 'ivysaur': 'bulbasaur', 'bulbasaur': None}
    return review_path, review, predecessors, adapter, crop


def test_base_stage_uses_reviewed_native_parent_tile(tmp_path, reviewed_base):
    from scripts.run_photoquilt import prepare_base_stage

    review_path, review, predecessors, adapter, crop = reviewed_base
    species, tile_species, output, selected, details = prepare_base_stage(
        'venusaur', tmp_path, review_path, predecessors, adapter,
    )
    assert (species, tile_species, output.name) == ('bulbasaur', 'venusaur', 'venusaur-child-1-2-child-3-4')
    assert selected.tobytes() == crop.tobytes()
    assert details == {
        'root_species': 'venusaur', 'parent_species': 'ivysaur', 'parent_node_id': 'root-1-2',
        'parent_tile': [3, 4], 'parent_mosaic_sha256': review['mosaic_sha256'],
        'parent_run_sha256': review['run_sha256'], 'parent_review_sha256': file_sha256(review_path),
        'parent_tile_rgb_sha256': review['sample_crop_rgb_sha256'],
    }


@pytest.mark.parametrize('field,value,match', [
    ('run_sha256', 'b' * 64, 'run record differs'),
    ('sample_tile', [3, 5], 'native crop differs'),
    ('sample_crop_sha256', 'b' * 64, 'reviewed crop file differs'),
])
def test_base_stage_rejects_stale_review(tmp_path, reviewed_base, field, value, match):
    from scripts.run_photoquilt import prepare_base_stage

    review_path, review, predecessors, adapter, _ = reviewed_base
    review[field] = value
    review_path.write_text(json.dumps(review))
    with pytest.raises(RuntimeError, match=match):
        prepare_base_stage('venusaur', tmp_path, review_path, predecessors, adapter)
