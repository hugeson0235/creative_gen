"""Use the exact Pokédex profile portrait and a verified landscape for each PhotoQuilt target."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.data_v3 import _background

SIZE = 512
PROFILE = 'gen1-pokedex-portrait-natural-scenes'
PLAN = ROOT / 'runs/photoquilt-gen1/release-input/plan.json'
SITE = ROOT / 'web/dist/data'
CORPUS = Path('/dev/shm/creativegen-gen1-artwork-data')
LANCZOS = Image.Resampling.LANCZOS
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Crop coordinates are fractions of the verified EXIF-oriented photograph.
# The scene descriptions match the crops, so prompts never refer to cropped-out scenery.
SCENES = {
    'warm-granite': ('coast', (0.18, 0.34, 0.78, 0.99),
        'weathered warm grey and ochre granite shelves with layered stone, small cracks and soft afternoon daylight'),
    'ochre-desert': ('desert', (0.01, 0.36, 0.89, 0.99),
        'an Arizona desert trail with sunlit ochre rock, golden scrub, prickly pear and olive shrubs'),
    'golden-bank': ('lake', (0.48, 0.57, 0.99, 0.995),
        'a golden sandy bank with straw grass, small pebbles and tawny shoreline trees in soft natural light'),
    'lakeshore': ('lake', (0.01, 0.38, 0.62, 0.96),
        'a lake edge with pale ripples, wet sand, distant woodland and cool natural daylight'),
    'coastal-edge': ('coast', (0.05, 0.02, 0.90, 0.70),
        'a rocky coastal edge with blue sea, textured granite and natural sunlight'),
    'open-sky': ('lake', (0.03, 0.01, 0.76, 0.72),
        'an open lakeside landscape with rolling cloud, distant trees, water and soft directional daylight'),
    'woodland': ('forest', (0.07, 0.09, 0.94, 0.98),
        'a sheltered woodland with wild green foliage, tree branches and soft filtered natural light'),
    'fern-understory': ('forest', (0.30, 0.31, 0.995, 0.996),
        'a forest understory with leafy fronds, deep green shrubs and irregular patches of light'),
    'sunlit-clearance': ('forest', (0.16, 0.02, 0.75, 0.69),
        'a woodland opening among dark leaves and boughs with sunlight filtered through the canopy'),
    'green-valley': ('meadow', (0.13, 0.05, 0.73, 0.85),
        'a rolling green meadow with varied fields, distant deciduous greenery and soft daylight'),
    'meadow-edge': ('meadow', (0.02, 0.31, 0.48, 0.93),
        'a grassy meadow edge with scattered dark trees, layered green grass and open natural daylight'),
    'rock-grass': ('desert', (0.26, 0.31, 0.99, 0.88),
        'a dry hillside with warm sandstone, straw grasses, low scrub and sunny natural light'),
    'cool-rock': ('coast', (0.29, 0.28, 0.96, 0.96),
        'a shaded coastal rock shelf with silver grey granite, mineral texture and cool daylight'),
}

TYPE_SCENES = {
    'normal': ('green-valley', 'meadow-edge', 'golden-bank'),
    'fire': ('warm-granite', 'ochre-desert', 'golden-bank', 'rock-grass'),
    'water': ('lakeshore', 'coastal-edge', 'open-sky'),
    'electric': ('rock-grass', 'green-valley', 'open-sky'),
    'grass': ('woodland', 'fern-understory', 'meadow-edge'),
    'ice': ('cool-rock', 'lakeshore', 'open-sky'),
    'fighting': ('warm-granite', 'rock-grass', 'golden-bank'),
    'poison': ('fern-understory', 'woodland', 'rock-grass'),
    'ground': ('rock-grass', 'warm-granite', 'ochre-desert'),
    'flying': ('open-sky', 'green-valley', 'coastal-edge'),
    'psychic': ('sunlit-clearance', 'meadow-edge', 'warm-granite'),
    'bug': ('fern-understory', 'woodland', 'meadow-edge'),
    'rock': ('warm-granite', 'rock-grass', 'cool-rock'),
    'ghost': ('woodland', 'fern-understory', 'sunlit-clearance'),
    'dragon': ('warm-granite', 'coastal-edge', 'green-valley'),
    'steel': ('cool-rock', 'warm-granite', 'rock-grass'),
    'fairy': ('sunlit-clearance', 'green-valley', 'meadow-edge'),
}

# Use three distinct, warm natural crops for the previously blue-prone fire line.
FIXED_SCENES = {'charizard': 'warm-granite', 'charmeleon': 'ochre-desert', 'charmander': 'golden-bank'}


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def licensed_photos(corpus, provenance):
    required = {source for source, _, _ in SCENES.values()}
    rows = {item['key']: item for item in provenance['background_records'] if item['key'] in required}
    if rows.keys() != required:
        raise ValueError('Missing a pinned background photograph')
    return {key: (_background({**row, 'raw': (corpus / row['source_file']).read_bytes()}), row)
            for key, row in rows.items()}


def source_image(site, profiles, entry):
    path = profiles[str(entry['id'])]['art']
    expected = f'art/{entry["id"]}.webp'
    if path != expected:
        raise ValueError(f'Unexpected served portrait URL for {entry["name"]}: {path}')
    local = site / 'dex' / path
    with Image.open(local) as raw:
        if raw.format != 'WEBP' or 'A' not in raw.getbands():
            raise ValueError(f'Expected a transparent served WebP portrait for {entry["name"]}')
        rgba = raw.convert('RGBA')
    box = rgba.getchannel('A').getbbox()
    if box is None:
        raise ValueError(f'Empty served portrait for {entry["name"]}')
    return rgba, box, {
        'path': local.relative_to(ROOT).as_posix() if local.is_relative_to(ROOT) else str(local),
        'site_relative_url': f'data/dex/{path}', 'profile_id': entry['id'],
        'sha256': sha(local), 'decoded_rgba_sha256': digest(rgba.tobytes()),
        'width': rgba.width, 'height': rgba.height, 'alpha_bbox': list(box),
    }


def find_crop(photograph, bounds, variation):
    left, top, right, bottom = [round(edge * dimension) for edge, dimension in zip(bounds, photograph.size * 2)]
    edge = round(min(right - left, bottom - top) * (0.92 + 0.08 * variation[0] / 255))
    x = left + round((right - left - edge) * variation[1] / 255)
    y = top + round((bottom - top - edge) * variation[2] / 255)
    return [x, y, x + edge, y + edge]


def landscape(entry, rgba, photos):
    variation = hashlib.sha256(entry['name'].encode()).digest()
    if entry['name'] in FIXED_SCENES:
        options = (FIXED_SCENES[entry['name']],)
    else:
        options = TYPE_SCENES[entry['types'][0]]
    foreground = np.asarray(rgba, dtype=np.float32)
    occupied = foreground[:, :, 3] >= 250
    if not occupied.any():
        occupied = foreground[:, :, 3] > 90
    subject_luma = float(np.median(foreground[:, :, :3][occupied] @ LUMA))
    candidates = []
    for index, scene in enumerate(options):
        key, bounds, description = SCENES[scene]
        photo, record = photos[key]
        crop = find_crop(photo, bounds, variation[3 * index:3 * index + 3])
        image = photo.crop(crop).resize((SIZE, SIZE), LANCZOS).filter(ImageFilter.GaussianBlur(2.2))
        rgb = np.asarray(image, dtype=np.float32)[SIZE//4:3*SIZE//4, SIZE//4:3*SIZE//4]
        bg = float(np.median(rgb @ LUMA))
        difference = abs(subject_luma - bg)
        # Favour predictable separation while retaining photographic variety within each type.
        variation_score = (variation[20 + index] / 255 - 0.5) * 22
        blue = float((rgb[..., 2] - rgb[..., 0] > 20).mean())
        penalty = blue * 85 if entry['types'][0] == 'fire' else 0
        candidates.append((min(difference, 54) + variation_score - penalty, scene, image, record,
                           crop, bg, blue, description))
    _, scene, image, record, crop, bg, blue, description = max(candidates, key=lambda row: row[0])
    # Only change the photograph when the subject needs separation. The source artwork is untouched.
    brightness = 1.0
    if abs(subject_luma - bg) < 36:
        aim = subject_luma - 40 if subject_luma >= 115 else subject_luma + 40
        brightness = round(float(np.clip(aim / max(bg, 1), 0.77, 1.24)), 4)
        image = ImageEnhance.Brightness(image).enhance(brightness)
    return image, {**{key: record[key] for key in ('key', 'title', 'author', 'license', 'license_url',
                  'source_page_revision', 'original_url', 'sha256', 'source_file')}, 'scene': scene,
                  'photo_crop': crop, 'description': description, 'brightness': brightness, 'blur_at_512': 2.2,
                  'reference_background_cool_fraction': round(blue, 5)}


def compose(rgba, source_box, background):
    source = rgba.crop(source_box)
    scale = 390 / max(source.size)
    size = tuple(max(1, round(edge * scale)) for edge in source.size)
    fitted = source.resize(size, LANCZOS)
    left, top = (SIZE - fitted.width) // 2, (SIZE - fitted.height) // 2
    canvas = background.convert('RGBA')
    shape = Image.new('L', (SIZE, SIZE), 0)
    baseline = top + fitted.height - 7
    radius_x = fitted.width // 3
    ImageDraw.Draw(shape).ellipse((SIZE//2-radius_x, baseline-8, SIZE//2+radius_x, baseline+8), fill=55)
    shadow = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
    shadow.putalpha(shape.filter(ImageFilter.GaussianBlur(9)))
    canvas.alpha_composite(shadow)
    canvas.alpha_composite(fitted, (left, top))
    mask = Image.new('L', (SIZE, SIZE), 0)
    mask.paste(fitted.getchannel('A'), (left, top))
    fitted_pixels = np.asarray(fitted)
    opaque = fitted_pixels[..., 3] == 255
    frame = np.asarray(canvas)[top:top+fitted.height, left:left+fitted.width, :3]
    if not np.array_equal(frame[opaque], fitted_pixels[..., :3][opaque]):
        raise ValueError('Composition changed opaque resampled foreground colors')
    details = {'source_alpha_bbox': list(source_box), 'foreground_size': list(size),
               'foreground_offset': [left, top], 'foreground_bbox': list(mask.getbbox()),
               'resampler': 'Lanczos', 'fitted_rgba_sha256': digest(fitted.tobytes()),
               'opaque_foreground_pixels_verified': int(opaque.sum()),
               'underlaid_contact_shadow': {'opacity': 55, 'blur': 9}}
    return canvas.convert('RGB'), mask, details


def prepare(plan_path, site, corpus, output, requested):
    plan = read(plan_path)
    catalog_path = Path(plan['catalog'])
    paths = plan['paths']
    site_catalog = site / 'catalog.json'
    profiles_path = site / 'dex/profiles.json'
    profiles = read(profiles_path)
    catalog = {row['name']: row for row in read(catalog_path)['species']}
    live = {row['name']: row for row in read(site_catalog)['species']}
    families = list(dict.fromkeys(requested)) or list(paths)
    selected = sorted({name for family in families for name in paths[family]}, key=lambda name: catalog[name]['id'])
    if (plan['profile'] != 'gen1-photoquilt-100k' or sha(catalog_path) != plan['catalog_sha256']
            or Counter(map(len, paths.values())) != {2: 40, 3: 16}
            or len({name for chain in paths.values() for name in chain}) != 126
            or any((catalog[name]['id'], catalog[name]['types']) != (live[name]['id'], live[name]['types'])
                   for name in selected)):
        raise ValueError('The current Pokédex profile IDs differ from the pinned Gen I evolution plan')
    artwork_provenance = corpus / 'provenance.json'
    provenance = read(artwork_provenance)
    if provenance.get('metadata_sha256') != plan['dataset_metadata_sha256']:
        raise ValueError('Portrait background source does not match the pinned Gen I run')
    photos = licensed_photos(corpus, provenance)
    input_info = {'schema_version': 1, 'profile': PROFILE, 'original_plan_sha256': sha(plan_path),
                  'site_profiles_sha256': sha(profiles_path), 'site_catalog_sha256': sha(site_catalog),
                  'corpus_provenance_sha256': sha(artwork_provenance), 'families': families, 'species': {}}
    plan['portrait_targets'] = {}
    plan['portrait_target_profile'] = PROFILE
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix='.portrait-inputs-') as tmp:
        stage = Path(tmp) / 'input'
        (stage / 'targets').mkdir(parents=True)
        for name in selected:
            art, box, portrait = source_image(site, profiles, live[name])
            scene_image, scene = landscape(catalog[name], art, photos)
            target, mask, placement = compose(art, box, scene_image)
            relative = Path('targets') / f'{name}.png'
            mask_relative = Path('targets') / f'{name}-mask.png'
            target.save(stage / relative, format='PNG', compress_level=4)
            mask.save(stage / mask_relative, format='PNG', compress_level=4)
            binding = {'path': str(output / relative), 'sha256': sha(stage / relative), 'size': [SIZE, SIZE],
                       'rgb_sha256': digest(target.tobytes()), 'mask_path': str(output / mask_relative),
                       'mask_sha256': sha(stage / mask_relative), 'portrait_sha256': portrait['sha256']}
            input_info['species'][name] = {'name': name, 'id': catalog[name]['id'],
                   'types': catalog[name]['types'], 'portrait': portrait, 'background': scene,
                   'placement': placement, 'target': binding}
            plan['portrait_targets'][name] = binding
        for family in families:
            plan['targets'][family] = {key: plan['portrait_targets'][family][key] for key in ('path', 'sha256')}
            for name in paths[family]:
                appearance, separator, _ = plan['prompts'][family]['species'][name].partition(', in ')
                if not separator:
                    raise ValueError(f'No appearance field in the pinned prompt for {name}')
                setting = input_info['species'][name]['background']['description']
                prompt = f'{appearance}, in {setting}, original body colors, natural tonal variation, detailed illustration'
                plan['prompts'][family]['species'][name] = prompt
                input_info['species'][name]['prompt'] = prompt
        write_json(stage / 'plan.json', plan)
        input_info['plan_sha256'] = sha(stage / 'plan.json')
        input_info['target_count'] = len(selected)
        input_info['scene_counts'] = dict(sorted(Counter(row['background']['scene'] for row in input_info['species'].values()).items()))
        write_json(stage / 'portrait-targets.json', input_info)
        stage.rename(output)
    print(json.dumps({'plan': str(output / 'plan.json'), 'provenance': str(output / 'portrait-targets.json'),
                      'targets': len(selected), 'families': len(families), 'scenes': input_info['scene_counts']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--plan', default=PLAN, type=Path)
    parser.add_argument('--site-data', default=SITE, type=Path)
    parser.add_argument('--corpus', default=CORPUS, type=Path)
    parser.add_argument('--family', action='append', default=[], help='Prepare only this terminal species; may be repeated')
    args = parser.parse_args()
    try:
        prepare(args.plan.resolve(), args.site_data.resolve(), args.corpus.resolve(), args.output.resolve(), args.family)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
