"""Render the atlas's PhotoQuilt entries with its fine-tuned Pokémon model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256

UPSTREAM = ROOT / 'PhotoQuilt'
SOURCE = UPSTREAM / 'sd21/run_sd21_mosaic.py'
UPSTREAM_COMMIT = '60a1b1a3b95f00f47d2c5a82caa9c5976c693194'
REFERENCE_MODEL = 'Manojb/stable-diffusion-2-1-base'
REFERENCE_REVISION = '0094d483a120f3f33dafbd187ea4aa60d10de75c'
RECIPE = ROOT / 'recipes/gallery-v4-nested16.json'
SELECTION = ROOT / 'runs/photoquilt-finetuned'
UPSTREAM_DEFAULTS = {
    'bootstrap_size': 768, 'tile_size': 512, 'tile_overlap': 0, 'steps': 50,
    'noise_steps': 35, 'guidance_scale': 7.5, 'tile_batch': 4, 'seed': 0, 'dtype': 'float16',
}
FULL_TRAINING_STEPS = 65536
GEN1_TRAINING_STEPS = 100_000
UNET_WEIGHTS = 'diffusion_pytorch_model.safetensors'


def resolve_adapter(recipe, override=None):
    if override is None:
        adapter = ROOT / recipe['adapter']
        training_record = ROOT / recipe['training_record']
        display_path = recipe['adapter']
    else:
        adapter = Path(override).expanduser().resolve()
        if adapter.is_dir():
            adapter /= 'pytorch_lora_weights.safetensors'
        if adapter.suffix != '.safetensors':
            raise ValueError('Expected a LoRA .safetensors file or its completed training directory')
        training_record = adapter.with_name('training.json')
        display_path = str(adapter.relative_to(ROOT) if adapter.is_relative_to(ROOT) else adapter)

    adapter_sha256 = file_sha256(adapter)
    training_bytes = training_record.read_bytes()
    training_sha256 = hashlib.sha256(training_bytes).hexdigest()
    if override is None and (adapter_sha256, training_sha256) != (
        recipe['adapter_sha256'], recipe['training_record_sha256'],
    ):
        raise RuntimeError('The fine-tuned model differs from the selected gallery model')

    training = json.loads(training_bytes)
    if (training.get('model'), training.get('revision'), training.get('adapter_sha256')) != (
        MODEL_ID, MODEL_REVISION, adapter_sha256
    ):
        raise RuntimeError('The training record does not bind this base model and adapter')
    provenance = {'path': display_path, 'sha256': adapter_sha256}
    if override is not None:
        completed, cumulative = training.get('completed_steps'), training.get('cumulative_steps')
        if (
            training.get('status') != 'complete' or not training.get('identity')
            or type(completed) is not int or type(cumulative) is not int or not 0 < completed <= cumulative
        ):
            raise RuntimeError('The adapter requires a completed training record with valid step counts')
        provenance.update(training_record_sha256=training_sha256, training_identity=training['identity'])
    provenance['cumulative_steps'] = training['cumulative_steps']
    return adapter, provenance


def resolve_full_model(directory, *, expected_steps=FULL_TRAINING_STEPS):
    if type(expected_steps) is not int or expected_steps <= 0:
        raise ValueError('A full checkpoint requires a positive optimizer update count')
    checkpoint = Path(directory).expanduser().resolve()
    receipt = checkpoint / 'training.json'
    unet = checkpoint / 'unet'
    raw = receipt.read_bytes()
    training = json.loads(raw)
    expected = {
        'status': 'complete', 'model': MODEL_ID, 'revision': MODEL_REVISION,
        'training_method': 'full_unet_finetune', 'initialization': 'pristine_pretrained',
        'target_steps': expected_steps, 'completed_steps': expected_steps,
    }
    if (any(training.get(key) != value for key, value in expected.items())
            or not re.fullmatch(r'[0-9a-f]{64}', str(training.get('identity', '')))):
        raise RuntimeError('PhotoQuilt requires the completed pristine full UNet training run')
    weights_hash = file_sha256(unet / UNET_WEIGHTS)
    config_hash = file_sha256(unet / 'config.json')
    if (weights_hash, config_hash) != (training.get('unet_sha256'), training.get('unet_config_sha256')):
        raise RuntimeError('Dense UNet weights or configuration differ from the completion receipt')
    relative = checkpoint.relative_to(ROOT) if checkpoint.is_relative_to(ROOT) else checkpoint
    return checkpoint, {
        'path': str(relative), 'kind': 'full_unet_checkpoint', 'sha256': weights_hash,
        'config_sha256': config_hash, 'cumulative_steps': expected_steps,
        'training_record_sha256': hashlib.sha256(raw).hexdigest(), 'training_identity': training['identity'],
    }


def checked_tile(coordinate):
    if (not isinstance(coordinate, (list, tuple)) or len(coordinate) != 2
            or any(type(number) is not int or not 0 <= number < 16 for number in coordinate)):
        raise ValueError('Child tile is outside the 16 by 16 grid')
    return coordinate


def crop_parent_mosaic(parent, row, col):
    mosaic = Path(parent['mosaic'])
    with mosaic.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != parent['mosaic_sha256']:
            raise RuntimeError('Parent mosaic changed after rendering')
        stream.seek(0)
        with Image.open(stream) as image:
            if image.format != 'PNG' or image.size != (8192, 8192) or image.mode != 'RGB':
                raise RuntimeError('Invalid parent mosaic')
            x, y = col * 512, row * 512
            return image.crop((x, y, x + 512, y + 512))


def verify_selected_pixels(review, review_path, stage, selected):
    rgb_digest = hashlib.sha256(selected.tobytes()).hexdigest()
    if review[f'{stage}_crop_rgb_sha256'] != rgb_digest:
        raise RuntimeError('The native crop differs from the reviewed parent tile')
    crop_path = review_path.parent / review[f'{stage}_crop']
    with crop_path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != review[f'{stage}_crop_sha256']:
            raise RuntimeError('The reviewed crop file differs from its recorded digest')
        stream.seek(0)
        with Image.open(stream) as crop:
            if (crop.format, crop.mode, crop.size, crop.tobytes()) != ('PNG', 'RGB', (512, 512), selected.tobytes()):
                raise RuntimeError('The reviewed crop pixels differ from the native tile')
    return rgb_digest


def prepare_two_stage_base(root_species, base, output_root, review_path, adapter_sha256):
    root_path = (output_root / root_species / 'run.json').resolve()
    root_raw = root_path.read_bytes()
    root_digest = hashlib.sha256(root_raw).hexdigest()
    root = json.loads(root_raw)
    review_raw = review_path.read_bytes()
    review = json.loads(review_raw)
    if ((root['species'], root['tile_species'], root['tile_size']) != (root_species, base, 512)
            or root.get('parent_species') is not None or root['adapter']['sha256'] != adapter_sha256
            or (review_path.parent / review['run']).resolve() != root_path or review['run_sha256'] != root_digest
            or review['adapter_sha256'] != adapter_sha256
            or any(review[key] != root[key] for key in ('species', 'tile_species', 'mosaic_sha256', 'target_sha256'))
            or file_sha256(Path(root['target'])) != root['target_sha256']):
        raise RuntimeError('The reviewed outer run does not match the two-stage evolution line')
    row, col = checked_tile(review['parent_tile'])
    selected = crop_parent_mosaic(root, row, col)
    rgb_digest = verify_selected_pixels(review, review_path, 'parent', selected)
    details = {
        'cycle_length': 2, 'root_species': root_species, 'parent_species': root_species,
        'parent_node_id': 'root', 'parent_tile': [row, col], 'parent_mosaic_sha256': root['mosaic_sha256'],
        'parent_run_sha256': root_digest, 'parent_review_sha256': hashlib.sha256(review_raw).hexdigest(),
        'parent_tile_rgb_sha256': rgb_digest,
    }
    return base, root_species, output_root / f'{root_species}-child-{row}-{col}', selected, details


def prepare_base_stage(root_species, output_root, review_path, predecessors, adapter_sha256):
    middle = predecessors[root_species]
    base = predecessors.get(middle)
    if not base or base not in predecessors or predecessors[base] is not None:
        raise ValueError('A recursive base mosaic requires a three-stage evolution line')

    review_raw = review_path.read_bytes()
    review = json.loads(review_raw)
    parent_path = (review_path.parent / review['run']).resolve()
    parent_raw = parent_path.read_bytes()
    parent_digest = hashlib.sha256(parent_raw).hexdigest()
    if review['run_sha256'] != parent_digest:
        raise RuntimeError('The reviewed parent run record differs from the current record')
    parent = json.loads(parent_raw)
    outer_row, outer_col = checked_tile(parent['parent_tile'])
    child_name = f'{root_species}-child-{outer_row}-{outer_col}'
    root = json.loads((output_root / root_species / 'run.json').read_bytes())
    if (
        parent_path != (output_root / child_name / 'run.json').resolve()
        or (root['species'], root['tile_species'], root['tile_size']) != (root_species, middle, 512)
        or (parent['species'], parent['tile_species'], parent['tile_size']) != (middle, base, 512)
        or parent['parent_species'] != root_species
        or parent['parent_mosaic_sha256'] != root['mosaic_sha256']
        or root['adapter']['sha256'] != adapter_sha256
        or parent['adapter']['sha256'] != adapter_sha256
    ):
        raise RuntimeError('The reviewed run does not match this evolution line or adapter')
    if (
        (review['species'], review['tile_species'], review['adapter_sha256']) != (middle, base, adapter_sha256)
        or review['mosaic_sha256'] != parent['mosaic_sha256']
        or review['target_sha256'] != parent['target_sha256']
        or file_sha256(Path(parent['target'])) != parent['target_sha256']
    ):
        raise RuntimeError('The base review does not match its recorded render')

    row, col = checked_tile(review['sample_tile'])
    selected = crop_parent_mosaic(parent, row, col)
    rgb_digest = verify_selected_pixels(review, review_path, 'sample', selected)
    details = {
        'root_species': root_species, 'parent_species': middle, 'parent_node_id': f'root-{outer_row}-{outer_col}',
        'parent_tile': [row, col], 'parent_mosaic_sha256': parent['mosaic_sha256'],
        'parent_run_sha256': parent_digest, 'parent_review_sha256': hashlib.sha256(review_raw).hexdigest(),
        'parent_tile_rgb_sha256': rgb_digest,
    }
    return base, root_species, output_root / f'{child_name}-child-{row}-{col}', selected, details


def run_node(root_species, parent_tile, output_root, *, adapter_override=None, full_model=None,
             base_review=None, gen1_plan=None, portrait_species=None):
    import diffusers
    from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import load_file
    import torch
    import transformers

    git = ['git', '-C', str(UPSTREAM)]
    if subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() != UPSTREAM_COMMIT:
        raise RuntimeError('Unexpected PhotoQuilt revision')
    if subprocess.check_output([*git, 'status', '--porcelain'], text=True).strip():
        raise RuntimeError('PhotoQuilt checkout must be clean')

    recipe = json.loads((gen1_plan or RECIPE).read_bytes())
    line = recipe['paths'][root_species] if gen1_plan is not None else None
    if gen1_plan is not None and (recipe['profile'] != 'gen1-photoquilt-100k' or full_model is None
                                  or len(line) not in (2, 3) or line[-1] != root_species):
        raise ValueError('Expected a two- or three-stage Gen I line and a completed dense UNet')
    if portrait_species is not None and (line is None or portrait_species not in line
                                        or parent_tile is not None or base_review is not None):
        raise ValueError('Choose a canonical portrait stage from the pinned Gen I line')
    if full_model is not None and adapter_override is not None:
        raise ValueError('Choose one trained checkpoint')
    if full_model is not None:
        steps = GEN1_TRAINING_STEPS if gen1_plan is not None else FULL_TRAINING_STEPS
        model_path, adapter_provenance = resolve_full_model(full_model, expected_steps=steps)
        if gen1_plan is not None:
            training = json.loads((model_path / 'training.json').read_bytes())
            if (training['dataset_metadata_sha256'] != recipe['dataset_metadata_sha256']
                    or training['config']['foreground_weight'] != 12):
                raise RuntimeError('The completed checkpoint does not match the Gen I release training plan')
    else:
        model_path, adapter_provenance = resolve_adapter(recipe, adapter_override)
    adapter_sha256 = adapter_provenance['sha256']

    catalog = json.loads((ROOT / recipe['catalog']).read_bytes())
    predecessors = {entry['name']: entry['predecessor'] for entry in catalog['species']}
    if line is not None and (any(name not in predecessors for name in line)
                             or [predecessors[name] for name in line] != [None, *line[:-1]]):
        raise ValueError('The Gen I catalog differs from the requested evolution path')
    prompts = recipe['prompts'][root_species]['species']
    species = root_species
    output = output_root / species
    target = (Path(recipe['targets'][species]['path']) if gen1_plan is not None else
              ROOT / recipe['output_root'] / species / 'guided/nodes/root/target.png')
    parent_details = {}
    portrait = None
    if portrait_species is not None:
        species = portrait_species
        tile_species = line[line.index(species) - 1]
        portrait = recipe['portrait_targets'][species]
        target = Path(portrait['path'])
        output = output_root / species
    elif base_review is not None:
        if parent_tile is not None:
            raise ValueError('Choose a parent tile or a base-stage review')
        if line is not None and len(line) == 2:
            species, tile_species, output, image_crop, parent_details = prepare_two_stage_base(
                root_species, line[0], output_root, base_review, adapter_sha256,
            )
        else:
            species, tile_species, output, image_crop, parent_details = prepare_base_stage(
                root_species, output_root, base_review, predecessors, adapter_sha256,
            )
    elif parent_tile is not None:
        row, col = checked_tile(parent_tile)
        parent = json.loads((output / 'run.json').read_bytes())
        species = predecessors[root_species]
        if (
            (parent['species'], parent['tile_species'], parent['tile_size']) != (root_species, species, 512)
            or parent['adapter']['sha256'] != adapter_sha256
        ):
            raise RuntimeError('Parent run does not match the child evolution line or adapter')
        image_crop = crop_parent_mosaic(parent, row, col)
        output = output_root / f'{root_species}-child-{row}-{col}'
        parent_details = {
            'parent_species': root_species, 'parent_tile': [row, col],
            'parent_mosaic_sha256': parent['mosaic_sha256'],
        }
    if base_review is None and portrait is None:
        tile_species = predecessors[species]
    if parent_details:
        target = output / 'parent-tile.png'
    if tile_species not in prompts:
        raise ValueError('No predecessor prompt for this gallery node')

    # Only the upstream loader is wrapped. PhotoQuilt still owns its complete
    # bootstrap, noise injection, denoising and full-canvas decode.
    sys.path.insert(0, str(SOURCE.parent))
    spec = importlib.util.spec_from_file_location('official_photoquilt_sd21', SOURCE)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    if upstream.DEFAULT_MODEL != REFERENCE_MODEL:
        raise RuntimeError('The upstream reference model changed')
    base_scheduler_config = Path(hf_hub_download(
        MODEL_ID, 'scheduler/scheduler_config.json',
        revision=MODEL_REVISION, local_files_only=True,
    ))
    schedule_proof = {}
    adapter_name = 'pokemon'

    class PokemonPipeline(StableDiffusionPipeline):
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            if name != REFERENCE_MODEL:
                raise RuntimeError('Unexpected PhotoQuilt reference model')
            loading = {'subfolder': 'unet', 'use_safetensors': True,
                       'local_files_only': True, 'torch_dtype': kwargs['torch_dtype']}
            if full_model is not None:
                unet = UNet2DConditionModel.from_pretrained(str(model_path), **loading)
                state = unet.state_dict()
                with safe_open(str(model_path / 'unet' / UNET_WEIGHTS), framework='pt', device='cpu') as source:
                    if not state or set(source.keys()) != set(state):
                        raise RuntimeError('The loaded UNet does not match the dense checkpoint topology')
                    for key, actual in state.items():
                        if not torch.equal(actual.cpu(), source.get_tensor(key).to(actual.dtype)):
                            raise RuntimeError(f'Loaded UNet tensor differs: {key}')
                schedule_proof.update(verified_unet_tensors=len(state),
                                      verified_unet_parameters=sum(p.numel() for p in unet.parameters()))
                print(f'Full UNet {adapter_sha256} verified ({len(state)} tensors).', flush=True)
            else:
                unet = UNet2DConditionModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, variant='fp16', **loading)
            pipe = StableDiffusionPipeline.from_pretrained(
                name, revision=REFERENCE_REVISION, variant='fp16', use_safetensors=True,
                local_files_only=True, unet=unet, **kwargs,
            )
            # The official scheduler remains in the pipeline. Its effective
            # DDIM configuration must be compatible with the trained UNet.
            scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            reference = DDIMScheduler.from_config(json.loads(base_scheduler_config.read_bytes()))
            scheduler.set_timesteps(UPSTREAM_DEFAULTS['steps'])
            reference.set_timesteps(UPSTREAM_DEFAULTS['steps'])
            def config(item):
                return {key: value for key, value in item.config.items() if not key.startswith('_')}

            if (
                config(scheduler) != config(reference)
                or not torch.equal(scheduler.betas, reference.betas)
                or not torch.equal(scheduler.alphas_cumprod, reference.alphas_cumprod)
                or not torch.equal(scheduler.timesteps, reference.timesteps)
            ):
                raise RuntimeError('The resolved DDIM schedule differs from official PhotoQuilt')
            if full_model is None:
                pipe.load_lora_weights(str(model_path.parent), weight_name=model_path.name, adapter_name=adapter_name)
                if pipe.get_active_adapters() != [adapter_name]:
                    raise RuntimeError('The Pokémon adapter is not active')
                weights = load_file(str(model_path))
                for key, weight in weights.items():
                    module, direction = key.removeprefix('unet.').split('.lora.')
                    layer = pipe.unet.get_submodule(module)
                    projection = {'down.weight': layer.lora_A, 'up.weight': layer.lora_B}[direction]
                    loaded = projection[adapter_name].weight.detach().cpu()
                    if not torch.equal(loaded, weight.to(loaded.dtype)):
                        raise RuntimeError(f'Loaded adapter tensor differs: {key}')
                if not weights:
                    raise RuntimeError('Adapter is empty')
                schedule_proof['verified_adapter_tensors'] = len(weights)
                print(f'Active adapter {adapter_sha256} verified ({len(weights)} tensors).', flush=True)
            schedule_proof.update(
                trained_base_scheduler_sha256=file_sha256(base_scheduler_config),
                scheduler_config=config(scheduler), timesteps=scheduler.timesteps.tolist(),
                injection_timestep=int(scheduler.timesteps[UPSTREAM_DEFAULTS['steps'] - UPSTREAM_DEFAULTS['noise_steps']]),
            )
            print('DDIM schedule matches stock.', flush=True)
            return pipe

    upstream.StableDiffusionPipeline = PokemonPipeline
    command = [
        str(SOURCE), '--height', '8192', '--width', '8192',
        '--base-image', str(target), '--prompt', prompts[species], '--tile-prompt', prompts[tile_species],
        '--save-bootstrap', '--output-dir', str(output),
    ]
    launcher_command = sys.argv.copy()
    sys.argv = command
    args = upstream.parse_args()
    if any(getattr(args, key) != value for key, value in UPSTREAM_DEFAULTS.items()):
        raise RuntimeError('PhotoQuilt defaults differ from the release settings')
    controls = {key: getattr(args, key) for key in ('width', 'height', 'model', *UPSTREAM_DEFAULTS)}
    output.mkdir(parents=True, exist_ok=False)
    if parent_details:
        image_crop.save(target)
    target_sha256 = file_sha256(target)
    if not parent_details:
        if portrait is not None:
            expected_target = portrait['sha256']
        elif gen1_plan is not None:
            expected_target = recipe['targets'][species]['sha256']
        else:
            expected_target = file_sha256(ROOT / recipe['output_root'] / species / 'bootstrap/nodes/root/target.png')
        if target_sha256 != expected_target:
            raise RuntimeError('The root target differs from the pinned image')
    print(f'Upstream command: {json.dumps(command)}', flush=True)
    print(f'Resolved controls: {json.dumps(controls)}', flush=True)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    try:
        upstream.main()
    finally:
        sys.argv = launcher_command

    mosaics = list(output.glob('sd21_mosaic_*/mosaic.png'))
    if len(mosaics) != 1:
        raise RuntimeError('Expected one official mosaic output')
    mosaic = mosaics[0]
    with Image.open(mosaic) as image:
        if image.size != (args.width, args.height) or image.mode != 'RGB':
            raise RuntimeError('Unexpected mosaic dimensions or mode')
        image.verify()
    if target_sha256 != file_sha256(target):
        raise RuntimeError('Target changed during rendering')

    record = {
        'species': species, 'tile_species': tile_species, 'mosaic': str(mosaic), 'target': str(target),
        'tile_size': args.tile_size, 'upstream_commit': UPSTREAM_COMMIT,
        'command': [sys.executable, *launcher_command], 'upstream_command': command,
        'launcher_sha256': file_sha256(Path(__file__)), 'resolved_parameters': controls,
        'parameters': {**controls, 'model': MODEL_ID, 'model_revision': MODEL_REVISION},
        'checkpoint_revision': MODEL_REVISION, 'checkpoint_variant': 'fp16', 'checkpoint_name': MODEL_ID,
        'reference_pipeline': {'model': REFERENCE_MODEL, 'revision': REFERENCE_REVISION},
        'adapter': adapter_provenance,
        'bootstrap_mode': 'base-image; upstream VAE sample uses globally seeded torch RNG',
        'source_sha256': file_sha256(SOURCE), 'tiling_sha256': file_sha256(SOURCE.parent / 'tiling.py'),
        'mosaic_sha256': file_sha256(mosaic), 'target_sha256': target_sha256,
        'torch': torch.__version__, 'diffusers': diffusers.__version__, 'transformers': transformers.__version__,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
        'elapsed_seconds': time.monotonic() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        'schedule_proof': schedule_proof, **parent_details,
    }
    if gen1_plan is not None:
        record['gen1_line'] = line
        record['gen1_plan_sha256'] = file_sha256(gen1_plan)
    if portrait is not None:
        record['portrait_target'] = portrait
    atomic_json(output / 'run.json', record)
    print(f'PhotoQuilt run record: {output / "run.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root_species')
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--adapter', type=Path, help='Completed training directory or final LoRA .safetensors file')
    weights.add_argument('--full-model', type=Path, help='Completed full UNet checkpoint')
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument('--parent-tile', type=int, nargs=2, metavar=('ROW', 'COL'))
    parent.add_argument('--base-review', type=Path, help='Reviewed earlier-stage crop for a mosaic using final-species tiles')
    parent.add_argument('--portrait-species', help='Use this Gen I stage’s canonical Pokédex portrait target')
    parser.add_argument('--gen1-plan', type=Path, help='Use the pinned Gen I gallery plan and 100,000-step full UNet')
    parser.add_argument('--output-root', type=Path, default=SELECTION)
    options = parser.parse_args()
    run_node(options.root_species, options.parent_tile, options.output_root.resolve(), adapter_override=options.adapter,
             full_model=options.full_model, base_review=options.base_review, gen1_plan=options.gen1_plan,
             portrait_species=options.portrait_species)


if __name__ == '__main__':
    main()
