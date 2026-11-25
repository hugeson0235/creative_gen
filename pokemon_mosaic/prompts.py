"""Versioned text-only subject and background controls; no inference references."""
from copy import deepcopy

FEATURES = {
 'bulbasaur':'a small turquoise quadruped with dark patches and a green plant bulb on its back',
 'ivysaur':'a blue-green quadruped with a closed pink flower bud and broad leaves on its back',
 'venusaur':'a broad green quadruped with a fully open pink flower with pale spots and broad leaves on its back',
 'charmander':'a small orange lizard with a rounded head, cream belly and flaming tail',
 'charmeleon':'a red bipedal lizard with one pointed head crest, cream belly, small clawed arms and flaming tail',
 'charizard':'an orange dragon with two large green-webbed wings, cream belly and flaming tail',
 'squirtle':'a small blue turtle with a brown shell, cream belly and curled tail',
 'wartortle':'a blue turtle with a brown shell, feathery ears and a fluffy white tail',
 'blastoise':'a bulky blue turtle with a brown shell, cream belly and two silver water cannons above its shoulders',
 'abra':'a small yellow creature with closed eyes, pointed ears, brown shoulder pads and a long tail',
 'kadabra':'a yellow creature with a long mustache, forehead star, brown torso and one silver spoon',
 'alakazam':'a yellow creature with a long mustache, brown torso and two silver spoons',
 'gastly':'a floating black round head with large eyes and fangs surrounded by purple gas',
 'haunter':'a floating purple ghost with a triangular head and two detached clawed hands',
 'gengar':'a round purple ghost with short limbs, a spiky back, red eyes and a wide grin',
 'dratini':'a small blue serpentine dragon with a white belly and white ear fins',
 'dragonair':'a long blue serpentine dragon with a white belly, white ear wings and blue neck and tail beads',
 'dragonite':'a stout orange dragon with legs, antennae, a cream belly and two small green wings',
}
PALETTE = {
 'white':{'name':'white','hex':'#FFFFFF'},
 'ivory':{'name':'warm ivory','hex':'#F2EBDD'},
 'warm-gray':{'name':'pale warm gray','hex':'#DDDAD5'},
 'sand':{'name':'pale sand','hex':'#E5D6C2'},
 'lavender':{'name':'pale lavender','hex':'#E8E2EF'},
 'sage':{'name':'pale sage','hex':'#E3EBDD'},
}
FAMILIES = {
 'venusaur':['bulbasaur','ivysaur','venusaur'],
 'charizard':['charmander','charmeleon','charizard'],
 'blastoise':['squirtle','wartortle','blastoise'],
 'alakazam':['abra','kadabra','alakazam'],
 'gengar':['gastly','haunter','gengar'],
 'dragonite':['dratini','dragonair','dragonite'],
}
FAMILY_BACKGROUNDS = {'venusaur':'ivory','charizard':'warm-gray','blastoise':'ivory',
                      'alakazam':'lavender','gengar':'ivory','dragonite':'lavender'}
NEGATIVE_V2 = ('text, watermark, signature, cropped, malformed, blurry, landscape, scenery, '
               'wallpaper, crowded scene, patterned background, busy background, multiple characters')


def resolve_prompts(profile, path):
    if profile != 'pokemon-v2':
        raise ValueError(f'Unknown prompt profile: {profile}')
    species_prompts, backgrounds = {}, {}
    for species in path:
        if species not in FEATURES:
            raise ValueError(f'No validated subject description for {species}')
        family = next(root for root,members in FAMILIES.items() if species in members)
        background = PALETTE[FAMILY_BACKGROUNDS[family]]
        species_prompts[species] = (f'A full body illustration of {species}, a Pokemon character, '
                                   f'{FEATURES[species]}, centered on a plain solid {background["name"]} background')
        backgrounds[species] = deepcopy(background)
    return {'profile':profile,'version':1,'species':species_prompts,
            'backgrounds':backgrounds,'negative_prompt':NEGATIVE_V2}


def validate_prompt_plan(plan, path):
    if not isinstance(plan,dict) or not isinstance(plan.get('profile'),str) or not plan['profile']:
        raise ValueError('Prompt plan requires a named profile')
    if not isinstance(plan.get('negative_prompt'),str):
        raise ValueError('Prompt plan requires an explicit negative prompt')
    if 'target_seed' in plan and (type(plan['target_seed']) is not int or not 0 <= plan['target_seed'] < 2**63):
        raise ValueError('target_seed must be an integer in [0, 2**63)')
    if set(plan.get('species',{})) != set(path):
        raise ValueError('Prompt plan must cover exactly the requested evolution path')
    if any(not isinstance(value,str) or not value.strip() for value in plan['species'].values()):
        raise ValueError('Every species prompt must be nonempty')
    if 'tile_batching' in plan:
        batching = plan['tile_batching']
        if (not isinstance(batching,dict) or set(batching) != {'version','size'}
            or type(batching.get('version')) is not int or batching['version'] != 1
            or type(batching.get('size')) is not int or not 1 <= batching['size'] <= 8):
            raise ValueError('tile_batching requires version 1 and an integer size between 1 and 8')
    if 'tile_context' in plan:
        from .contextual import validate_context
        validate_context(plan, path)
    return deepcopy(plan)


def resolve_tile_context(plan, species, seed, node_id, row, col, crop):
    """Legacy exports do not need the optional contextual module installed."""
    if not plan or 'tile_context' not in plan:
        return {'prompt':plan['species'][species] if plan else None,'controls':{}}
    from .contextual import resolve_tile_context as resolve
    return resolve(plan,species,seed,node_id,row,col,crop)
