import hashlib
import json

import pytest
from PIL import Image

from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, file_sha256


def test_default_recipe_resolves_without_a_prepared_release_run():
    from scripts.generate_photoquilt_targets import SOURCE_PLAN, load_source

    plan, prompts, _ = load_source(SOURCE_PLAN, ())
    assert SOURCE_PLAN.parent.name == 'recipes'
    assert len(plan['paths']) == 56
    assert len(prompts) == 126
    assert 'green-webbed wings' in prompts['charizard']
    assert 'flaming tail' in plan['prompts']['charizard']['species']['charmander']


@pytest.fixture
def generation_inputs(tmp_path):
    paths = {
        'charizard': ['charmander', 'charmeleon', 'charizard'],
        'vaporeon': ['eevee', 'vaporeon'], 'jolteon': ['eevee', 'jolteon'],
        'flareon': ['eevee', 'flareon'],
    }
    for number in range(52):
        name = f'terminal-{number}'
        paths[name] = [f'base-{number}'] + ([f'middle-{number}'] if number < 15 else []) + [name]
    entries = {}
    prompts = {}
    for family, line in paths.items():
        prompts[family] = {'species': {}}
        for index, name in enumerate(line):
            entries.setdefault(name, {'id': len(entries) + 1, 'name': name, 'types': ['fire' if family == 'charizard' else 'normal'],
                                      'predecessor': line[index - 1] if index else None})
            prompts[family]['species'][name] = f'Full body {name}, Pokemon, author description of {name}, in {family} text scene'
    catalog = tmp_path / 'catalog.json'
    filler = [{'id': number, 'name': f'single-{number}', 'types': ['normal'], 'predecessor': None}
              for number in range(len(entries) + 1, 152)]
    catalog.write_text(json.dumps({'species': [*entries.values(), *filler]}))
    plan = tmp_path / 'source-plan.json'
    plan.write_text(json.dumps({
        'profile': 'gen1-photoquilt-100k', 'catalog': str(catalog), 'catalog_sha256': file_sha256(catalog),
        'dataset_metadata_sha256': 'd' * 64, 'species_paths_sha256': 'e' * 64, 'paths': paths, 'prompts': prompts,
        'targets': {name: {'path': str(tmp_path / 'nonexistent-artwork.png'), 'sha256': 'b' * 64} for name in paths},
    }))
    model = tmp_path / 'checkpoint'
    unet = model / 'unet'
    unet.mkdir(parents=True)
    weights = unet / 'diffusion_pytorch_model.safetensors'
    weights.write_bytes(b'dense weights fixture')
    config = unet / 'config.json'
    config.write_text('{}')
    (model / 'training.json').write_text(json.dumps({
        'status': 'complete', 'identity': 'a' * 64, 'model': MODEL_ID, 'revision': MODEL_REVISION,
        'training_method': 'full_unet_finetune', 'initialization': 'pristine_pretrained',
        'completed_steps': 100000, 'target_steps': 100000, 'unet_sha256': file_sha256(weights),
        'unet_config_sha256': file_sha256(config), 'dataset_metadata_sha256': 'd' * 64,
        'training_images': 1134, 'config': {'foreground_weight': 12}, 'trainable_parameters': 865_910_724,
        'changed_unet_tensors': 686,
    }))
    return plan, model


def test_full_plan_covers_every_species_using_only_prompt_and_seed(tmp_path, generation_inputs):
    from scripts.generate_photoquilt_targets import generate_targets

    source_plan, model = generation_inputs
    output = tmp_path / 'generated'
    calls = {}

    def render(prompt, seed):
        assert prompt not in calls
        calls[prompt] = seed
        return Image.new('RGB', (512, 512), (seed % 256, 100, 200))

    generate_targets(source_plan, model, output, render=render)
    saved = json.loads((output / 'plan.json').read_text())
    provenance = json.loads((output / 'target-provenance.json').read_text())
    assert saved['portrait_target_profile'] == 'gen1-sd2-prompt-targets'
    assert len(saved['paths']) == len(saved['targets']) == 56
    assert len(calls) == len(saved['portrait_targets']) == len(provenance['species']) == 126
    assert set(saved['portrait_targets']) == {name for stages in saved['paths'].values() for name in stages}
    assert sum(map(len, saved['paths'].values())) == 128
    assert saved['target_provenance']['sha256'] == file_sha256(output / 'target-provenance.json')
    assert saved['portrait_targets'] == provenance['species']
    target = saved['portrait_targets']['charizard']
    assert target['source'] == 'text-to-image'
    assert target['model'] == MODEL_ID
    assert target['model_revision'] == MODEL_REVISION
    assert target['unet_sha256'] == file_sha256(model / 'unet/diffusion_pytorch_model.safetensors')
    assert 'author description of charizard' in target['prompt']
    assert calls[target['prompt']] == target['seed']
    assert target['sha256'] == file_sha256(output / 'targets/charizard.png')
    assert saved['targets']['charizard'] == {key: target[key] for key in ('path', 'sha256')}
    with Image.open(output / 'targets/charizard.png') as image:
        assert (image.format, image.size, image.mode) == ('PNG', (512, 512), 'RGB')
        assert image.getpixel((0, 0)) == (target['seed'] % 256, 100, 200)
        assert target['rgb_sha256'] == hashlib.sha256(image.tobytes()).hexdigest()


def test_one_family_runs_reuse_shared_targets_and_repair_corrupt_files(tmp_path, generation_inputs):
    from scripts.generate_photoquilt_targets import generate_targets

    source_plan, model = generation_inputs
    output = tmp_path / 'generated'
    calls = []

    def render(prompt, seed):
        calls.append(prompt)
        return Image.new('RGB', (512, 512), (seed % 256, 100, 200))

    generate_targets(source_plan, model, output, families=['vaporeon'], render=render)
    initial = json.loads((output / 'plan.json').read_text())
    assert set(initial['paths']) == {'vaporeon'}
    assert len(calls) == 2
    generate_targets(source_plan, model, output, families=['flareon', 'vaporeon'], render=render)
    expanded = json.loads((output / 'plan.json').read_text())
    assert set(expanded['paths']) == {'flareon', 'vaporeon'}
    assert expanded['portrait_targets']['eevee'] == initial['portrait_targets']['eevee']
    assert len(calls) == 3
    (output / 'targets/vaporeon.png').write_bytes(b'damaged')
    generate_targets(source_plan, model, output, families=['flareon', 'vaporeon'], render=render)
    assert len(calls) == 4
    assert file_sha256(output / 'targets/vaporeon.png') == expanded['portrait_targets']['vaporeon']['sha256']


def test_refuses_incomplete_training_before_creating_targets(tmp_path, generation_inputs):
    from scripts.generate_photoquilt_targets import generate_targets

    source_plan, model = generation_inputs
    receipt = model / 'training.json'
    training = json.loads(receipt.read_text())
    receipt.write_text(json.dumps({**training, 'completed_steps': 99999}))
    output = tmp_path / 'generated'

    with pytest.raises(RuntimeError, match='completed pristine'):
        generate_targets(source_plan, model, output, families=['vaporeon'], render=lambda *_: pytest.fail('unexpected inference'))
    assert not output.exists()
