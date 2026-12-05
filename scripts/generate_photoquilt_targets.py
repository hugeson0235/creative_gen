"""Sample Gen I PhotoQuilt targets from text using the pinned 100k SD2 model."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256, stable_seed
from pokemon_mosaic.export import atomic_image
from scripts.render_photoquilt_gen1 import verify_model

SOURCE_PLAN = ROOT / 'recipes/photoquilt-gen1-prompt-targets.json'
PROFILE = 'gen1-sd2-prompt-targets'
SIZE = 512
NEGATIVE_PROMPT = 'cropped, close-up, duplicate figures, text, watermark, signature, blurry'
SCENES = {
    'bug': 'a fern-filled glade', 'dragon': 'a rocky headland',
    'electric': 'a grassy ridge', 'fairy': 'a sunlit flower meadow',
    'fighting': 'an open rocky plateau', 'fire': 'a sunlit ochre desert trail',
    'flying': 'a hillside with open sky', 'ghost': 'a misty woodland clearing',
    'grass': 'a green woodland clearing', 'ground': 'a dry sandstone ravine',
    'ice': 'a bright snowy shore', 'normal': 'a sunlit meadow',
    'poison': 'a shadowed grove', 'psychic': 'a clearing among weathered stone pillars',
    'rock': 'a rocky sandstone slope', 'steel': 'a bare gray stone terrace',
    'water': 'a pebbled lakeshore',
}


def load_source(plan_path, families):
    source_bytes = plan_path.read_bytes()
    source = json.loads(source_bytes)
    paths = source['paths']
    catalog_path = (ROOT / source['catalog']).resolve()
    catalog_bytes = catalog_path.read_bytes()
    catalog = json.loads(catalog_bytes)['species']
    names = {name for line in paths.values() for name in line}
    if (
        source['profile'] != 'gen1-photoquilt-100k'
        or hashlib.sha256(catalog_bytes).hexdigest() != source['catalog_sha256']
        or [entry['id'] for entry in catalog] != list(range(1, 152))
        or Counter(map(len, paths.values())) != {2: 40, 3: 16}
        or len(names) != 126 or paths.keys() != source['prompts'].keys()
    ):
        raise ValueError('Expected the pinned Gen I metadata for 126 species and 56 evolution paths')

    species = {entry['name']: entry for entry in catalog}
    appearances = {}
    for family, line in paths.items():
        prompts = source['prompts'][family]['species']
        if (
            family != line[-1] or set(prompts) != set(line)
            or [species[name]['predecessor'] for name in line] != [None, *line[:-1]]
        ):
            raise ValueError(f'Invalid evolution metadata for {family}')
        for name in line:
            appearance, separator, _ = prompts[name].partition(', in ')
            if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name) or not separator or not appearance.strip():
                raise ValueError(f'Missing safe filename or authored appearance description for {name}')
            if appearances.setdefault(name, appearance) != appearance:
                raise ValueError(f'Authored appearance description differs across families for {name}')

    missing = set(families) - paths.keys()
    if missing:
        raise ValueError(f'Unknown terminal species: {", ".join(sorted(missing))}')
    selected_paths = {family: line for family, line in paths.items() if not families or family in families}
    selected = {name for line in selected_paths.values() for name in line}
    prompts = {
        name: f'{appearances[name]}, in {SCENES[species[name]["types"][0]]}, centered composition, '
              'clear silhouette, natural colors, detailed illustration'
        for name in species if name in selected
    }
    plan = {key: source[key] for key in ('profile', 'catalog_sha256', 'species_paths_sha256', 'dataset_metadata_sha256')}
    plan.update(catalog=str(catalog_path), paths=selected_paths,
                prompts={family: source['prompts'][family] for family in selected_paths})
    return plan, prompts, hashlib.sha256(source_bytes).hexdigest()


def make_renderer(checkpoint, settings):
    from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    import torch

    dtype = torch.float16 if settings['dtype'] == 'float16' else torch.float32
    loading = {'local_files_only': True, 'torch_dtype': dtype, 'use_safetensors': True}
    unet = UNet2DConditionModel.from_pretrained(str(checkpoint), subfolder='unet', **loading)
    pipeline = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, variant='fp16', unet=unet,
        safety_checker=None, requires_safety_checker=False, **loading,
    )
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.to(settings['device'])
    pipeline.set_progress_bar_config(disable=True)

    def render(prompt, seed):
        generator = torch.Generator(device='cpu').manual_seed(seed)
        with torch.inference_mode():
            result = pipeline(
                prompt=prompt, negative_prompt=settings['negative_prompt'], generator=generator,
                width=SIZE, height=SIZE, num_inference_steps=settings['steps'],
                guidance_scale=settings['guidance_scale'], eta=0.0, output_type='pil',
            )
        return result.images[0]

    return render


def generate_targets(plan_path, full_model, output, *, families=(), seed=0, steps=50,
                     guidance_scale=7.5, device='cuda', render=None):
    if not 0 <= seed < 2**63 or steps < 1 or not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError('Expected a nonnegative seed below 2**63, positive steps and finite nonnegative guidance')
    plan, prompts, source_digest = load_source(Path(plan_path), families)
    checkpoint, model_proof = verify_model(full_model, plan)
    output = Path(output).resolve()
    settings = {
        'master_seed': seed, 'steps': steps, 'guidance_scale': guidance_scale, 'device': device,
        'dtype': 'float16' if device.startswith('cuda') else 'float32', 'size': [SIZE, SIZE],
        'scheduler': 'DDIMScheduler', 'eta': 0.0, 'generator_device': 'cpu', 'negative_prompt': NEGATIVE_PROMPT,
    }
    recipe = {
        'schema_version': 1, 'profile': PROFILE, 'source_plan_sha256': source_digest,
        'model': MODEL_ID, 'model_revision': MODEL_REVISION, 'model_checkpoint': model_proof,
        'settings': settings, 'versions': {name: version(name) for name in ('torch', 'diffusers', 'transformers', 'Pillow')},
    }
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / '.target-progress.json'
    provenance_path = output / 'target-provenance.json'
    with (output / '.target-generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if progress_path.is_file():
            progress = json.loads(progress_path.read_bytes())
            if progress['recipe'] != recipe:
                raise ValueError('Output contains a different model or target recipe. Choose a new directory.')
        else:
            progress = {'recipe': recipe, 'species': {}}
            atomic_json(progress_path, progress)

        targets = {}
        for name, prompt in prompts.items():
            path = output / 'targets' / f'{name}.png'
            target_seed = stable_seed(seed, 'photoquilt-text-target', name)
            identity = {
                'path': str(path), 'size': [SIZE, SIZE], 'source': 'text-to-image',
                'prompt': prompt, 'seed': target_seed, 'model': MODEL_ID,
                'model_revision': MODEL_REVISION, 'unet_sha256': model_proof['sha256'],
            }
            cached = progress['species'].get(name, {})
            if (all(cached.get(key) == value for key, value in identity.items())
                    and path.is_file() and file_sha256(path) == cached.get('sha256')):
                targets[name] = cached
                continue
            if render is None:
                render = make_renderer(checkpoint, settings)
            image = render(prompt, target_seed)
            if image.mode != 'RGB' or image.size != (SIZE, SIZE):
                raise ValueError(f'Expected a {SIZE}×{SIZE} RGB target for {name}')
            digest = atomic_image(path, image, compress_level=4)
            target = {**identity, 'sha256': digest, 'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest()}
            progress['species'][name] = targets[name] = target
            atomic_json(progress_path, progress)
            print(json.dumps({'target': name, 'sha256': digest, 'seed': target_seed}), flush=True)

        provenance = {**recipe, 'families': list(plan['paths']), 'target_count': len(targets), 'species': targets}
        atomic_json(provenance_path, provenance)
        plan.update(
            targets={family: {key: targets[family][key] for key in ('path', 'sha256')} for family in plan['paths']},
            portrait_targets=targets, portrait_target_profile=PROFILE,
            target_provenance={'path': str(provenance_path), 'sha256': file_sha256(provenance_path)},
        )
        atomic_json(output / 'plan.json', plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=SOURCE_PLAN)
    parser.add_argument('--full-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--family', action='append', default=[], help='Generate only this terminal family. Repeat as needed.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--guidance-scale', type=float, default=7.5)
    parser.add_argument('--device', default='cuda')
    options = parser.parse_args()
    plan = generate_targets(options.plan, options.full_model, options.output, families=options.family,
                            seed=options.seed, steps=options.steps, guidance_scale=options.guidance_scale,
                            device=options.device)
    print(json.dumps({'plan': str(options.output.resolve() / 'plan.json'),
                      'targets': len(plan['portrait_targets']), 'families': len(plan['paths'])}))


if __name__ == '__main__':
    main()
