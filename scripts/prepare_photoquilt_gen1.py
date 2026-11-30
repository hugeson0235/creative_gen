"""Prepare the pinned Gen I PhotoQuilt release inputs without loading a model."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokemon_mosaic.contextual import FEATURES_V3
from pokemon_mosaic.data_artwork import GEN1_INDEX, GEN1_SCOPE
from pokemon_mosaic.data_v2 import FAMILIES, _json

PROFILE = 'gen1-photoquilt-100k'
SCENES_BY_TYPE = {
    'bug': ('forest', 'meadow'), 'dragon': ('coast', 'lake'),
    'electric': ('meadow', 'ruins'), 'fairy': ('meadow', 'forest'),
    'fighting': ('meadow', 'ruins'), 'fire': ('desert', 'ruins'),
    'flying': ('meadow', 'coast'), 'ghost': ('ruins', 'forest'),
    'grass': ('forest', 'meadow'), 'ground': ('desert', 'ruins'),
    'ice': ('coast', 'lake'), 'normal': ('meadow', 'forest'),
    'poison': ('forest', 'ruins'), 'psychic': ('ruins', 'meadow'),
    'rock': ('desert', 'coast'), 'steel': ('ruins', 'coast'), 'water': ('lake', 'coast'),
}

FEATURES = {
    **FEATURES_V3,
    'rattata': 'a small purple rat with large front teeth, cream belly and a long curled tail',
    'raticate': 'a stocky brown rat with two prominent incisors, cream whiskers and a long bare tail',
    'spearow': 'a small brown bird with a pointed beak, red wings and a pale striped chest',
    'fearow': 'a lanky brown bird with a long pointed beak, broad wings and a red crest',
    'ekans': 'a coiled purple snake with a yellow neck band and yellow tail rattle',
    'arbok': 'a purple cobra with a broad hood bearing an orange-and-black face pattern',
    'pikachu': 'a yellow mouse with red cheeks, long black-tipped ears and a lightning-bolt tail',
    'raichu': 'an orange mouse with yellow cheeks, brown feet and a long lightning-shaped tail',
    'sandshrew': 'a small yellow burrowing creature with brick-patterned armor and white belly',
    'sandslash': 'a yellow burrowing creature with large claws and a back covered in brown quills',
    'nidoran-f': 'a pale blue rabbitlike quadruped with large ears, dark spots and small back spines',
    'nidorina': 'a blue spiny creature with broad ears, dark spots and sturdy clawed limbs',
    'nidoqueen': 'a large upright blue creature with a forehead horn, back spines and cream belly armor',
    'nidoran-m': 'a small purple rabbitlike quadruped with oversized ears and a prominent forehead horn',
    'nidorino': 'a purple spiny quadruped with a long forehead horn, large ears and darker spots',
    'nidoking': 'a large upright purple creature with a long horn, back spikes, thick tail and plated chest',
    'clefairy': 'a small pink fairy with a curled forelock, pointed ears and tiny wings',
    'clefable': 'an upright pink fairy with tall pointed ears, curled forelock and broad pink wings',
    'vulpix': 'a small russet fox with a curled forelock and six curled orange tails',
    'ninetales': 'a pale golden fox with a pointed muzzle and nine long flowing tails',
    'jigglypuff': 'a round pink creature with large turquoise eyes, pointed ears and a curled forelock',
    'wigglytuff': 'a plump pink creature with tall rabbit ears, turquoise eyes and a white belly',
    'zubat': 'a small blue eyeless bat with pointed ears, purple wing membranes and exposed fangs',
    'golbat': 'a large blue bat with purple wings and a huge open mouth lined with four fangs',
    'paras': 'a small orange insect carrying two red yellow-spotted mushrooms on its back',
    'parasect': 'an orange clawed insect under one giant red spotted mushroom with blank white eyes',
    'venonat': 'a round shaggy purple insect with large red compound eyes and two thin antennae',
    'venomoth': 'a pale lavender moth with broad veined wings, large eyes and a segmented body',
    'diglett': 'a small brown oval head with a pink nose poking from a mound of soil',
    'dugtrio': 'three brown oval heads with pink noses rising together from a single mound',
    'meowth': 'a small cream cat with a gold forehead coin, brown paws and a curled tail',
    'persian': 'a slim cream cat with a red forehead jewel, pointed ears and a long curled tail',
    'psyduck': 'a yellow duck with a wide cream bill, blank eyes and three dark head hairs',
    'golduck': 'a blue ducklike swimmer with webbed claws, a sharp bill and a red forehead jewel',
    'mankey': 'a shaggy cream monkey with a pink piglike nose, brown paws and a long tail',
    'primeape': 'a round shaggy cream monkey with a piglike nose, clenched brown fists and dark wrist bands',
    'growlithe': 'an orange puppy with black stripes, a cream muzzle and a fluffy pale mane',
    'arcanine': 'a large orange canine with black stripes, a thick cream mane and flowing pale tail',
    'machop': 'a small muscular blue-gray humanoid with three ridges on its head and red eyes',
    'machoke': 'a muscular gray humanoid with red arm markings and a dark belt around its waist',
    'machamp': 'a muscular gray humanoid with four arms, three head ridges and a golden-buckled belt',
    'tentacool': 'a small blue jellyfish with red domes and two long tentacles',
    'tentacruel': 'a large blue jellyfish with two huge red domes and many long gray tentacles',
    'geodude': 'a floating gray stone with a face and two muscular arms with clenched fists',
    'graveler': 'a rounded craggy gray rock creature with four arms and two short legs',
    'golem': 'a heavy round creature with layered brown rock armor, short limbs and a reptilian head',
    'ponyta': 'a cream-colored foal with an orange flame mane and flaming tail',
    'rapidash': 'a tall cream unicorn with one horn and a long mane and tail of orange flames',
    'slowpoke': 'a pink quadruped with a cream muzzle, vacant eyes and a long thick tail',
    'slowbro': 'an upright pink creature with a cream striped belly and a toothed spiral shell on its tail',
    'magnemite': 'a floating silver sphere with one eye, two horseshoe magnets and screw fittings',
    'magneton': 'a cluster of three connected one-eyed metal spheres with red-and-blue horseshoe magnets',
    'doduo': 'a brown flightless bird with two heads, two long necks and two long legs',
    'dodrio': 'a brown flightless bird with three crested heads, long legs and red tail feathers',
    'seel': 'a white seal with a short forehead horn, flippers and a split tail',
    'dewgong': 'a sleek white sea animal with a pointed forehead horn, broad flippers and flowing tail',
    'grimer': 'a small purple mound of sludge with round eyes and two raised arms',
    'muk': 'a wide purple sludge creature with a sagging mouth and long arms melting into the ground',
    'shellder': 'a purple bivalve with a dark face, round eyes and a pink protruding tongue',
    'cloyster': 'a spiny purple bivalve with nested shells and a black round face inside',
    'drowzee': 'a yellow tapir-like humanoid with a drooping trunk and brown lower body',
    'hypno': 'a yellow humanoid with pointed ears and a white neck ruff carrying a small pendulum',
    'krabby': 'a small red-orange crab with a cream underside and two raised pincers',
    'kingler': 'a red crustacean with a spiny head, cream underparts and one huge orange pincer',
    'voltorb': 'a smooth sphere with a red upper half, white lower half and narrow eyes',
    'electrode': 'a smooth grinning sphere with a white upper half and bright red lower half',
    'exeggcute': 'six pink egg-shaped seeds with expressive faces, some with cracked shells',
    'exeggutor': 'a walking palm tree with green fronds and three round yellow coconut faces',
    'cubone': 'a small brown biped wearing a white skull and carrying a short bone club',
    'marowak': 'a sturdy brown biped with an angular white skull, cream belly and a long bone club',
    'koffing': 'a round floating purple creature with vents and a pale skull-and-crossbones marking',
    'weezing': 'two uneven connected purple spheres with protruding vents and a pale skull marking',
    'rhyhorn': 'a gray armored quadruped with a nose horn and jagged plates on its back',
    'rhydon': 'an upright gray rhinoceros with a drill-shaped horn, heavy rock plates and a long tail',
    'horsea': 'a small blue seahorse with a tubular snout, cream belly and curled tail',
    'seadra': 'a spiny blue seahorse with a tubular snout, broad fins and a tightly curled tail',
    'goldeen': 'a small white fish with orange patches, flowing fins and a pointed forehead horn',
    'seaking': 'a large orange-and-white fish with black spots, broad pale fins and a forehead horn',
    'staryu': 'a brown five-pointed sea star with a gold setting and one central red jewel',
    'starmie': 'a purple sea star with ten layered rays and a faceted red jewel in a gold setting',
    'magikarp': 'an orange carp with a yellow crownlike dorsal fin, long whiskers and white side fins',
    'gyarados': 'a long blue sea serpent with a cream belly, wide fanged mouth and blue forehead crest',
    'eevee': 'a small brown foxlike creature with long ears, a cream neck ruff and bushy cream-tipped tail',
    'vaporeon': 'a sleek blue aquatic creature with finned ears, a white collar and a long fish tail',
    'jolteon': 'a yellow quadruped with pointed ears, spiky fur and a white spiked neck ruff',
    'flareon': 'an orange quadruped with a cream crest, thick cream mane and large fluffy tail',
    'omanyte': 'a small blue tentacled creature extending from a tan spiral shell',
    'omastar': 'a blue tentacled creature with a spiny spiral shell and a round toothed beak',
    'kabuto': 'a low domed brown fossil creature with dark underside, small legs and red eyes',
    'kabutops': 'an upright brown fossil creature with a pointed flat head and two blade-shaped arms',
}


def gen1_catalog(catalog: dict, index: dict) -> dict:
    previous = {row['name']: row for row in catalog['species']}
    ancestry = {name: path[:depth + 1] for path in index['paths'] for depth, name in enumerate(path)}
    entries = []
    for species in index['species']:
        name = species['species']
        path = ancestry.get(name, [name])
        entries.append({
            **previous.get(name, {}),
            'id': species['species_id'], 'name': name, 'display_name': species['display_name'],
            'types': species['types'], 'generation': 1, 'eligible': species['eligible'],
            'predecessor': path[-2] if len(path) > 1 else None, 'evolution_chain': path,
        })
    names = {entry['name'] for entry in entries}
    views = {
        name: {method: view for method, view in methods.items() if view['root_species'] in names}
        for name, methods in catalog['generated_views'].items() if name in names
    }
    return {
        **catalog, 'species': entries,
        'coverage': {**catalog['coverage'], 'species_count': len(entries), 'additional_ancestors': []},
        'gallery': [entry for entry in catalog['gallery'] if entry['species'] in names],
        'generated_views': {name: methods for name, methods in views.items() if methods},
    }


def choose_composite(rows: list[dict], primary_type: str) -> dict:
    scenes = SCENES_BY_TYPE.get(primary_type, ('meadow', 'forest'))
    ranked_scenes = {name: index for index, name in enumerate(scenes)}
    return min(rows, key=lambda row: (
        ranked_scenes.get(row['background_key'], len(scenes)), FAMILIES.index(row['source_family']),
        -row['subject_fraction'], row['file_name'],
    ))


def prompt_for(name: str, scene: str) -> str:
    return f'Full body {name}, Pokemon, {FEATURES[name]}, in {scene}, natural colors, detailed illustration'


def build_plan(dataset: Path, index_path: Path, catalog_path: Path, legacy_recipe: Path, output: Path) -> dict:
    output = output.resolve()
    if output.exists():
        raise ValueError(f'Release input directory already exists: {output}')
    index_bytes = index_path.read_bytes()
    if index_bytes != (dataset / GEN1_INDEX).read_bytes():
        raise ValueError('The Pokédex index differs from the verified corpus index')
    index = json.loads(index_bytes)
    paths = {path[-1]: path for path in index['paths']}
    eligible = {row['species'] for row in index['species'] if row['eligible']}
    if ([row['species_id'] for row in index['species']] != list(range(1, 152))
            or len(paths) != len(index['paths']) or len(paths) != 56
            or sum(len(path) == 2 for path in paths.values()) != 40
            or sum(len(path) == 3 for path in paths.values()) != 16
            or eligible != {name for path in paths.values() for name in path} or len(eligible) != 126
            or not eligible <= FEATURES.keys()):
        raise ValueError('Expected 126 Gen I species and 56 complete evolution paths with prompts')
    provenance = json.loads((dataset / 'provenance.json').read_bytes())
    data_recipe = json.loads((dataset / 'recipe.json').read_bytes())
    metadata = (dataset / 'metadata.jsonl').read_bytes()
    metadata_digest = sha256(metadata).hexdigest()
    if data_recipe.get('scope') != GEN1_SCOPE or metadata_digest != provenance['metadata_sha256']:
        raise ValueError('The Gen I training metadata differs from the verified corpus')
    species_rows = defaultdict(list)
    for line in metadata.splitlines():
        row = json.loads(line)
        species_rows[row['species']].append(row)
    if set(species_rows) != eligible or any(len(rows) != 9 for rows in species_rows.values()):
        raise ValueError('The Gen I training metadata must contain nine composites per eligible species')
    backgrounds = {row['key']: row['description'] for row in provenance['background_records']}
    current = json.loads(catalog_path.read_bytes())
    if current['schema_version'] != 1:
        raise ValueError('Expected a version 1 Pokédex catalog')
    catalog = gen1_catalog(current, index)
    legacy = json.loads(legacy_recipe.read_bytes())
    targets, prompts, selected_sources = {}, {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'release-input'
        (stage / 'targets').mkdir(parents=True)
        for terminal, path in paths.items():
            target = stage / 'targets' / f'{terminal}.png'
            if terminal in legacy['species']:
                source = ROOT / legacy['output_root'] / terminal / 'guided/nodes/root/target.png'
                raw = source.read_bytes()
                with Image.open(io.BytesIO(raw)) as image:
                    if (image.format, image.mode, image.size) != ('PNG', 'RGB', (512, 512)):
                        raise ValueError(f'Invalid previous PhotoQuilt target for {terminal}')
                    image.load()
                if set(legacy['prompts'][terminal]['species']) != set(path):
                    raise ValueError(f'Previous PhotoQuilt prompts for {terminal} differ from the Gen I path')
                prompts[terminal] = {'species': legacy['prompts'][terminal]['species']}
                selected_sources[terminal] = {'provenance': 'historical-target', 'source': str(source),
                                              'source_sha256': sha256(raw).hexdigest()}
                target.write_bytes(raw)
            else:
                rows = species_rows[terminal]
                row = choose_composite(rows, rows[0]['types'][0])
                source = dataset / row['file_name']
                raw = source.read_bytes()
                digest = sha256(raw).hexdigest()
                if digest != row['prepared_sha256']:
                    raise ValueError(f'Prepared artwork composite differs from its manifest for {terminal}')
                with Image.open(io.BytesIO(raw)) as image:
                    if (image.format, image.mode, image.size) != ('WEBP', 'RGB', (512, 512)):
                        raise ValueError(f'Invalid prepared artwork composite for {terminal}')
                    image.save(target, format='PNG', compress_level=4)
                prompts[terminal] = {
                    'species': {name: prompt_for(name, backgrounds[row['background_key']]) for name in path},
                }
                selected_sources[terminal] = {'provenance': 'approved-artwork-composite', 'source': str(source),
                                              'source_sha256': digest, 'source_family': row['source_family'],
                                              'background_key': row['background_key']}
            targets[terminal] = {'path': str(output / 'targets' / target.name),
                                 'sha256': sha256(target.read_bytes()).hexdigest()}
        catalog_bytes = _json(catalog)
        plan = {
            'profile': PROFILE, 'catalog': str(output / 'catalog.json'),
            'catalog_sha256': sha256(catalog_bytes).hexdigest(),
            'species_paths_sha256': sha256(index_bytes).hexdigest(),
            'paths': paths, 'targets': targets, 'prompts': prompts, 'dataset_metadata_sha256': metadata_digest,
        }
        (stage / 'catalog.json').write_bytes(catalog_bytes)
        (stage / 'plan.json').write_bytes(_json(plan))
        (stage / 'target-provenance.json').write_bytes(_json(selected_sources))
        stage.rename(output)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, default=ROOT / 'web/dist/data/catalog.json')
    parser.add_argument('--legacy-recipe', type=Path, default=ROOT / 'recipes/gallery-v4-nested16.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = build_plan(args.dataset.resolve(), args.index, args.catalog, args.legacy_recipe, args.output)
    print(json.dumps({'plan': str(args.output.resolve() / 'plan.json'), 'paths': len(plan['paths']),
                      'dataset_metadata_sha256': plan['dataset_metadata_sha256']}, indent=2))


if __name__ == '__main__':
    main()
