"""Versioned contextual prompts; scene selection uses generated pixels only."""
from copy import deepcopy
import math

from .core import stable_seed
from .prompts import FAMILIES, FEATURES

FAMILIES_V3 = {**deepcopy(FAMILIES),
    'butterfree':['caterpie','metapod','butterfree'],
    'beedrill':['weedle','kakuna','beedrill'],
    'pidgeot':['pidgey','pidgeotto','pidgeot'],
    'vileplume':['oddish','gloom','vileplume'],
    'victreebel':['bellsprout','weepinbell','victreebel'],
    'poliwrath':['poliwag','poliwhirl','poliwrath']}
FEATURES_V3 = {**FEATURES,
    'caterpie':'a green caterpillar with a red antenna, yellow rings and large eyes',
    'metapod':'a green angular crescent-shaped cocoon with two eyes',
    'butterfree':'a purple butterfly with large black-veined white wings and red eyes',
    'weedle':'a tan segmented caterpillar with a pink nose and white head horn',
    'kakuna':'a yellow pointed cocoon with dark triangular eyes',
    'beedrill':'a yellow and black striped bee with white wings and two long silver arm stingers',
    'pidgey':'a small brown bird with a cream chest and dark eye markings',
    'pidgeotto':'a brown bird with a cream chest, red crest and red tail feathers',
    'pidgeot':'a large brown bird with a cream chest and long flowing red and yellow crest',
    'oddish':'a round blue plant creature with red eyes, feet and five green leaves on its head',
    'gloom':'a blue plant creature with drooping eyes, a red spotted flower bud and dripping drool',
    'vileplume':'a blue plant creature under a huge red flower with five white-spotted petals',
    'bellsprout':'a thin yellow bell-shaped flower with a pink mouth, green leaf arms and brown stem legs',
    'weepinbell':'a yellow bell-shaped plant with a wide pink mouth, green leaf arms and a brown stem hook',
    'victreebel':'a yellow pitcher plant with a wide pink mouth, sharp teeth, green leaves and a long vine',
    'poliwag':'a small blue round tadpole with a white belly bearing a black spiral and a translucent tail',
    'poliwhirl':'a blue round frog with a white spiral belly, large eyes and white glove hands',
    'poliwrath':'a muscular blue frog with a white spiral belly, narrowed eyes and white fists'}

# Each scene contains several materials, spatial depth and natural color variation.
SCENES = {
    'forest':'a leafy forest clearing, textured earth, tree trunks and dappled sunlight',
    'lake':'a lake shore, rippling blue water, pebbles, reeds and distant green hills',
    'meadow':'an alpine meadow, flowers, green slopes, distant mountains and cloudy sky',
    'coast':'a rocky coast, layered gray stones, blue sea foam and cloudy sky',
    'desert':'a desert trail, ochre rocks, sandy earth, sparse shrubs and distant mountains',
    'ruins':'ancient stone ruins, mossy masonry, textured paths and trees in soft twilight'}
ROOT_SCENES = {'venusaur':'forest','charizard':'desert','blastoise':'lake','alakazam':'ruins',
    'gengar':'ruins','dragonite':'coast','butterfree':'meadow','beedrill':'forest',
    'pidgeot':'meadow','vileplume':'forest','victreebel':'forest','poliwrath':'lake'}
NEGATIVE_V3 = ('text, watermark, signature, cropped body, malformed anatomy, blurry, '
               'multiple characters, flat color background, color swatch, monochrome background')


def subject_prompt(species, scene):
    if species not in FEATURES_V3 or scene not in SCENES:
        raise ValueError('Unknown contextual subject or scene')
    return (f'Full body {species}, Pokemon, {FEATURES_V3[species]}, '
            f'in {SCENES[scene]}, natural colors, detailed illustration')


def contextual_plan(path, *, foreground_protection=.9, guidance_objective=None):
    if not path or any(name not in FEATURES_V3 for name in path):
        raise ValueError('Unknown contextual evolution path')
    root = next(root for root, members in FAMILIES_V3.items() if path[0] in members)
    plan = {'profile':'pokemon-contextual-v3','version':1,
        'species':{name:subject_prompt(name,ROOT_SCENES[root]) for name in path},
        'negative_prompt':NEGATIVE_V3,
        'tile_context':{'version':1,'rule':'generated-crop-rgb-v1',
                        'scenes':deepcopy(SCENES),'features':{n:FEATURES_V3[n] for n in path},
                        'foreground_protection':foreground_protection}}
    if guidance_objective is not None:
        plan['tile_context'].update(version=2, guidance_objective=guidance_objective)
    validate_context(plan, path)
    return plan


def validate_context(plan, path):
    if 'tile_context' not in plan:
        return
    context = plan['tile_context']
    version = context.get('version') if isinstance(context,dict) else None
    fields = {'version','rule','scenes','features','foreground_protection'}
    if version == 2:
        fields.add('guidance_objective')
    if (not set(path) <= FEATURES_V3.keys()
        or plan.get('profile') != 'pokemon-contextual-v3' or not isinstance(context,dict)
        or set(context) != fields
        or type(version) is not int or version not in (1,2)
        or context.get('rule') != 'generated-crop-rgb-v1'
        or context.get('scenes') != SCENES
        or context.get('features') != {name:FEATURES_V3.get(name) for name in path}):
        raise ValueError('Invalid versioned contextual prompt rules')
    if version == 2 and (not isinstance(context['guidance_objective'],str)
                         or context['guidance_objective'] not in ('rgb','rec709-luma')):
        raise ValueError('Invalid contextual guidance_objective')
    weight = context.get('foreground_protection')
    if type(weight) not in (int,float) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('foreground_protection must be finite in [0,1]')


def resolve_tile_context(plan, species, seed, node_id, row, col, crop):
    """Resolve actual prompt and optional backend controls identically for QA/resume."""
    if not plan or 'tile_context' not in plan:
        return {'prompt':plan['species'][species] if plan else None,'controls':{}}
    validate_context(plan, list(plan['species']))
    if crop is None:
        raise ValueError('Contextual prompts require the actual generated pixel crop')
    r,g,b = crop.convert('RGB').resize((1,1)).getpixel((0,0))
    if max(r,g,b) < 80:
        candidates = ['ruins','forest']
    elif b > r*1.1 and b > g*.95:
        candidates = ['lake','coast']
    elif g > r*1.05 and g > b:
        candidates = ['forest','meadow']
    elif r > b*1.15:
        candidates = ['desert','ruins']
    else:
        candidates = ['meadow','coast']
    scene = candidates[stable_seed(seed,node_id,'scene',row,col) % len(candidates)]
    controls = {'foreground_protection':plan['tile_context']['foreground_protection']}
    if plan['tile_context']['version'] == 2:
        controls['guidance_objective'] = plan['tile_context']['guidance_objective']
    return {'prompt':subject_prompt(species,scene),'controls':controls}
