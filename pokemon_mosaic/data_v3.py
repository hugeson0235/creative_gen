"""Prepare reproducible native-alpha Pokémon on licensed photographic scenery.

The photographs and character depictions are training inputs only. Composites
are augmentation, not independent character depictions or real Pokémon photos.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.parse

from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

from .contextual import FAMILIES_V3, FEATURES_V3
from .data_v2 import (FAMILIES, RAW_ROOT, REVISION, REPOSITORY, STYLES,
                      _decode, _download, _json, _png, _sha, _write)
from .evolution import predecessor_path

BACKGROUND_KEYS = ('forest', 'lake', 'meadow', 'coast', 'desert', 'ruins')
SUBJECT_FRACTIONS = (.45, .60)
LICENSES = {'CC0-1.0', 'public-domain-dedication'}


def select_species(catalog: dict) -> list[dict]:
    rows = {row['name']: row for row in catalog['species']}
    selected = set()
    for root, expected in FAMILIES_V3.items():
        chain = list(reversed(predecessor_path(catalog, root)))
        if chain != expected:
            raise ValueError(f'Incomplete or unexpected evolution chain for {root}: {chain}')
        selected.update(chain)
    if len(selected) != 36 or not selected <= FEATURES_V3.keys():
        raise ValueError('Expected diagnostic captions for exactly 36 species')
    return sorted((rows[name] for name in selected), key=lambda row: row['id'])


def _safe_https(value: str, hosts: set[str]) -> None:
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != 'https' or parsed.hostname not in hosts or parsed.username or parsed.password:
        raise ValueError('Unsafe or unsupported source URL')


def _background(record: dict) -> Image.Image:
    if record['key'] not in BACKGROUND_KEYS or record.get('license') not in LICENSES:
        raise ValueError('Unknown background or unverified license')
    for field in ('author', 'description'):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f'Background needs {field}')
    _safe_https(record['original_url'], {'upload.wikimedia.org'})
    _safe_https(record['source_page'], {'commons.wikimedia.org'})
    _safe_https(record['source_page_revision'], {'commons.wikimedia.org'})
    _safe_https(record['license_url'], {'creativecommons.org', 'web.archive.org'})
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(record['source_page_revision']).query)
    if not re.fullmatch(r'[1-9][0-9]*', query.get('oldid', [''])[0]):
        raise ValueError('Background source page must have a pinned revision')
    if _sha(record['raw']) != record['sha256']:
        raise ValueError('Background original-byte hash mismatch')
    if 'license_snapshot_raw' in record and _sha(record['license_snapshot_raw']) != record.get('license_snapshot_sha256'):
        raise ValueError('Background license snapshot hash mismatch')
    with Image.open(io.BytesIO(record['raw'])) as original:
        if original.width * original.height > 25_000_000 or min(original.size) < 16:
            raise ValueError('Invalid background dimensions')
        image = ImageOps.exif_transpose(original).convert('RGB')
    if max(ImageStat.Stat(image).stddev) < 8:
        raise ValueError('Background must contain visible non-monochromatic scenery')
    return image


def composite_context(source: Image.Image, background: Image.Image, *, subject_fraction: float,
                      key: str, size: int = 512) -> tuple[Image.Image, Image.Image, dict]:
    """Keep full alpha bounds, add an underlaid contact shadow and exact L mask.

    Placement and photograph crop are stable for the key. Foreground colors are
    never tinted; fully opaque pixels after geometric resampling are unchanged.
    The contact shadow is geometric augmentation rather than relighting.
    """
    if type(size) is not int or size < 16 or subject_fraction not in SUBJECT_FRACTIONS:
        raise ValueError('Invalid contextual image size or subject fraction')
    rgba = source.convert('RGBA')
    bounds = rgba.getchannel('A').getbbox()
    if bounds is None:
        raise ValueError('Empty transparent source')
    subject = rgba.crop(bounds)
    limit = round(size * subject_fraction)
    ratio = limit / max(subject.size)
    dimensions = tuple(max(1, round(value * ratio)) for value in subject.size)
    subject = subject.resize(dimensions, Image.Resampling.LANCZOS)
    # Separate deterministic controls, without a mutable global random generator.
    digest = hashlib.sha256(key.encode()).digest()
    center_x = size * (.44 + digest[0] / 255 * .12)
    ground_y = size * (.81 + digest[1] / 255 * .08)
    left = max(1, min(size-subject.width-1, round(center_x-subject.width/2)))
    top = max(1, min(size-subject.height-1, round(ground_y-subject.height)))
    photograph = background.convert('RGB')
    crop_side = max(1, round(min(photograph.size) * (.88 + digest[2]/255*.12)))
    crop_x = round((photograph.width-crop_side) * digest[3]/255)
    crop_y = round((photograph.height-crop_side) * digest[4]/255)
    crop = (crop_x, crop_y, crop_x+crop_side, crop_y+crop_side)
    canvas = photograph.crop(crop).resize((size,size), Image.Resampling.LANCZOS).convert('RGBA')
    shadow_mask = Image.new('L', (size,size), 0)
    shadow_draw = ImageDraw.Draw(shadow_mask)
    radius_x = max(2, round(subject.width*.37))
    radius_y = max(1, round(size*.018))
    baseline = top+subject.height-1
    shadow_draw.ellipse((round(center_x)-radius_x,baseline-radius_y,
                         round(center_x)+radius_x,baseline+radius_y),fill=64)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(max(1,size*.012)))
    shadow = Image.new('RGBA',(size,size),(0,0,0,0));shadow.putalpha(shadow_mask)
    canvas.alpha_composite(shadow)
    fitted = Image.new('RGBA',(size,size),(0,0,0,0));fitted.paste(subject,(left,top))
    canvas.alpha_composite(fitted)
    mask = fitted.getchannel('A')
    details = {'subject_fraction':subject_fraction,'source_alpha_bbox':list(bounds),
               'foreground_size':list(dimensions),'foreground_offset':[left,top],
               'foreground_bbox':list(mask.getbbox()),'background_crop':list(crop),
               'background_source_size':list(photograph.size),
               'contact_shadow':{'kind':'underlaid blurred black ellipse','peak_alpha':64,
                   'blur_radius':max(1,size*.012),'center':[round(center_x),baseline],
                   'radii':[radius_x,radius_y]},
               'placement_version':1,'placement_key':key}
    return canvas.convert('RGB'),mask,details


def contextual_caption(name: str, features: str, description: str) -> str:
    return f'Full body {name}, Pokemon, {features}, in {description}, natural colors.'


def prepare_sources(sources: list[dict], backgrounds: list[dict], output: Path, catalog: dict, *,
                    license_bytes: bytes, size: int = 512) -> dict:
    output = Path(output)
    entries = {row['name']:row for row in select_species(catalog)}
    expected = {(name,family) for name in entries for family in FAMILIES}
    keys = [(item['species'],item['family']) for item in sources]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError('Source coverage must be exactly 36 species × three depiction families')
    bg_keys = [item['key'] for item in backgrounds]
    if len(bg_keys)!=len(set(bg_keys)) or set(bg_keys)!=set(BACKGROUND_KEYS):
        raise ValueError('Background coverage must contain exactly six distinct scenes')
    for item in sources:
        if item['id']!=entries[item['species']]['id']:
            raise ValueError('Source species and numeric ID disagree')
    # Decode and validate every source before creating any prepared dataset files.
    decoded = {(item['species'],item['family']):_decode(item['raw'],item['family']) for item in sources}
    photos = {item['key']:_background(item) for item in backgrounds}
    backgrounds = sorted(backgrounds,key=lambda item:BACKGROUND_KEYS.index(item['key']))
    background_records = []
    for background in backgrounds:
        record = {key:value for key,value in background.items() if key not in {'raw','license_snapshot_raw'}}
        record['source_file'] = f"source/backgrounds/{record['key']}.jpg"
        _write(output/record['source_file'],background['raw'])
        if 'license_snapshot_raw' in background:
            record['license_snapshot_file'] = f"source/backgrounds/{record['key']}.commons.json"
            _write(output/record['license_snapshot_file'],background['license_snapshot_raw'])
        background_records.append(record)
    background_records = {item['key']:item for item in background_records}
    _write(output/'source/LICENCE.txt',license_bytes)
    source_records,rows = [],[]
    for item in sorted(sources,key=lambda item:(item['id'],FAMILIES.index(item['family']))):
        name,family = item['species'],item['family']
        original = decoded[(name,family)]
        extension = 'svg' if family=='dream-world' else 'png'
        source_file = f"source/{family}/{item['id']}.{extension}"
        _write(output/source_file,item['raw'])
        record = {'species':name,'pokemon_id':item['id'],'source_family':family,
                  'source_url':item['url'],'source_revision':REVISION,'source_file':source_file,
                  'source_sha256':_sha(item['raw']),'source_size':list(original.size),
                  'source_alpha_extrema':list(original.getchannel('A').getextrema())}
        source_records.append(record)
        for background in backgrounds:
            bg = background_records[background['key']]
            for fraction in SUBJECT_FRACTIONS:
                label = f'{round(fraction*100):02d}'
                key = f'{name}-{family}-{bg["key"]}-{label}'
                image,mask,placement = composite_context(original,photos[bg['key']],subject_fraction=fraction,key=key,size=size)
                prepared,mask_bytes = _png(image),_png(mask)
                file_name,mask_name = f'images/{key}.png',f'masks/{key}.png'
                _write(output/file_name,prepared);_write(output/mask_name,mask_bytes)
                caption = contextual_caption(name,FEATURES_V3[name],bg['description'])
                rows.append({**record,**placement,'file_name':file_name,'text':caption,'caption':caption,
                   'depiction_style':STYLES[family],'diagnostic_features':FEATURES_V3[name],
                   'background_key':bg['key'],'background_description':bg['description'],
                   'background_source_file':bg['source_file'],'background_source_sha256':bg['sha256'],
                   'background_source_page_revision':bg['source_page_revision'],
                   'prepared_sha256':_sha(prepared),'foreground_mask_file_name':mask_name,
                   'foreground_mask_sha256':_sha(mask_bytes),'width':size,'height':size})
    metadata = ''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in rows).encode()
    _write(output/'metadata.jsonl',metadata)
    report = {'schema_version':3,'source_repository':REPOSITORY,'source_revision':REVISION,
       'source_images':len(source_records),'background_source_images':len(backgrounds),'prepared_variants':len(rows),
       'counts':dict(sorted(Counter(row['species'] for row in rows).items())),
       'background_counts':dict(sorted(Counter(row['background_key'] for row in rows).items())),
       'source_family_counts':dict(sorted(Counter(row['source_family'] for row in source_records).items())),
       'subject_fraction_counts':dict(sorted(Counter(str(row['subject_fraction']) for row in rows).items())),
       'subject_fractions':list(SUBJECT_FRACTIONS),'size':size,'metadata_sha256':_sha(metadata),
       'source_records':source_records,'background_records':list(background_records.values()),
       'native_alpha_preserved':True,'mask_mode':'L','mask_definition':'Geometrically transformed native depiction alpha; contact shadows are excluded.',
       'svg_rasterization':'CairoSVG 2.8.2, longest viewBox dimension 1024 pixels, aspect ratio preserved',
       'learned_preprocessing':False,'foreground_color_augmentation':False,'flips_counted_as_examples':False,
       'independent_angles_verified':False,
       'depiction_note':'Three original depiction families per species; contextual composites and flips are augmentation, not new independent depictions.',
       'license':{'source_file':'source/LICENCE.txt','sha256':_sha(license_bytes),
          'source_url':f'{RAW_ROOT}/LICENCE.txt','repository_declared_license':'CC0-1.0',
          'artwork_notice':'All image contents within are Copyright The Pokémon Company.',
          'underlying_artwork_rights_verified':False,
          'note':'Repository CC0 and the explicit image copyright notice are separate facts; no independent artwork rights clearance is claimed.'},
       'inference_note':'Photographs, masks and character depictions are training inputs only; inference uses no source reference images.',
       'visual_origin':'Pinned native-alpha PokeAPI depictions composited onto six licensed photographs. No external generative-model data or learned matting/relighting.'}
    _write(output/'provenance.json',_json(report))
    return report


def _local(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Unsafe dataset file path')
    resolved = root/path
    if any(part.is_symlink() for part in [resolved,*resolved.parents] if part!=root.parent):
        raise ValueError('Symlinks are not accepted in datasets')
    return resolved


def validate_dataset(output: Path) -> dict:
    """Validate all original bytes, RGB composites, native alpha masks and counts."""
    output = Path(output)
    report = json.loads((output/'provenance.json').read_text())
    metadata = (output/'metadata.jsonl').read_bytes()
    if _sha(metadata)!=report['metadata_sha256']:
        raise ValueError('Dataset metadata hash mismatch')
    rows = [json.loads(line) for line in metadata.splitlines()]
    if len(rows)!=1296 or report['prepared_variants']!=len(rows):
        raise ValueError('Dataset variant coverage mismatch')
    if len({row['species'] for row in rows})!=36 or set(Counter(row['species'] for row in rows).values())!={36}:
        raise ValueError('Dataset species coverage mismatch')
    if set(Counter(row['background_key'] for row in rows).values())!={216}:
        raise ValueError('Dataset background balance mismatch')
    seen = set()
    for row in rows:
        key = row['species'],row['source_family'],row['background_key'],row['subject_fraction']
        if key in seen:
            raise ValueError('Duplicate contextual variant')
        seen.add(key)
        for field,hash_field,mode in [('file_name','prepared_sha256','RGB'),
                                      ('foreground_mask_file_name','foreground_mask_sha256','L')]:
            path = _local(output,row[field]);raw = path.read_bytes()
            if _sha(raw)!=row[hash_field]:
                raise ValueError(f'Dataset {field} hash mismatch')
            with Image.open(io.BytesIO(raw)) as image:
                if image.mode!=mode or image.size!=(row['width'],row['height']) or image.size!=(report['size'],report['size']):
                    raise ValueError(f'Invalid image/mask dimensions or mode: {field}')
                if mode=='L' and (image.getbbox() is None or image.getextrema()[0]!=0):
                    raise ValueError('Mask must have a foreground and visible background')
    for record in report['source_records']:
        if _sha(_local(output,record['source_file']).read_bytes())!=record['source_sha256']:
            raise ValueError('Depiction original-byte hash mismatch')
    for record in report['background_records']:
        if _sha(_local(output,record['source_file']).read_bytes())!=record['sha256']:
            raise ValueError('Background original-byte hash mismatch')
        if 'license_snapshot_file' in record and _sha(_local(output,record['license_snapshot_file']).read_bytes())!=record['license_snapshot_sha256']:
            raise ValueError('Background license snapshot hash mismatch')
    return report


def contact_sheet(output: Path, destination: Path) -> None:
    output,destination = Path(output),Path(destination)
    rows = [json.loads(line) for line in (output/'metadata.jsonl').read_text().splitlines()]
    lookup = {(row['species'],row['source_family'],row['background_key'],row['subject_fraction']):row for row in rows}
    cell,caption = 144,30
    sheet = Image.new('RGB',(9*cell,12*(cell+caption)+40),'white');draw = ImageDraw.Draw(sheet)
    draw.text((8,8),'Contextual training composites: all 36 species / three depiction families; rotating real scenes and sizes',fill='black')
    for row_index,chain in enumerate(FAMILIES_V3.values()):
        for stage_index,name in enumerate(chain):
            for family_index,family in enumerate(FAMILIES):
                bg = BACKGROUND_KEYS[(row_index+stage_index+family_index)%6]
                fraction = SUBJECT_FRACTIONS[(row_index+family_index)%2]
                record = lookup[(name,family,bg,fraction)]
                x,y = (stage_index*3+family_index)*cell,40+row_index*(cell+caption)
                with Image.open(output/record['file_name']) as image:
                    sheet.paste(image.resize((cell,cell),Image.Resampling.LANCZOS),(x,y))
                draw.text((x+2,y+cell),name.title(),fill='black')
                draw.text((x+2,y+cell+13),f'{family} / {bg}',fill='black')
    destination.parent.mkdir(parents=True,exist_ok=True);sheet.save(destination,quality=93)
    # The same depiction on every scene and size makes balance/placement inspectable.
    examples = Image.new('RGB',(6*256,2*(256+24)+36),'white');draw=ImageDraw.Draw(examples)
    draw.text((8,8),'Same Charmeleon depiction / all six photographs / 45% and 60% subject sizes',fill='black')
    for row_index,fraction in enumerate(SUBJECT_FRACTIONS):
        for col,bg in enumerate(BACKGROUND_KEYS):
            record = lookup[('charmeleon','official-artwork',bg,fraction)]
            x,y = col*256,36+row_index*280
            with Image.open(output/record['file_name']) as image:
                examples.paste(image.resize((256,256),Image.Resampling.LANCZOS),(x,y))
            draw.text((x+3,y+259),f'{bg} / {fraction:.0%}',fill='black')
    examples.save(destination.with_name('scene-variants.jpg'),quality=93)


def prepare_dataset(output: Path, catalog_path: Path, *, background_recipe: Path,
                    sheet_path: Path, reuse: Path | None = None) -> dict:
    output=Path(output);catalog=json.loads(Path(catalog_path).read_text())
    recipe=json.loads(Path(background_recipe).read_text())
    if recipe.get('schema_version')!=1 or not isinstance(recipe.get('backgrounds'),list):
        raise ValueError('Invalid background source recipe')
    jobs=[]
    for row in select_species(catalog):
        for family in FAMILIES:
            ext='svg' if family=='dream-world' else 'png'
            relative=f"source/{family}/{row['id']}.{ext}"
            jobs.append({'species':row['name'],'id':row['id'],'family':family,
                'url':f"{RAW_ROOT}/sprites/pokemon/other/{family}/{row['id']}.{ext}",'cache':output/relative,'relative':relative})
    def fetch(job:dict)->dict:
        # v2 originals are reusable only when their recorded URL and SHA match.
        if reuse is not None:
            old=Path(reuse)/job['relative'];sidecar=old.with_suffix(old.suffix+'.download.json')
            if old.exists() and sidecar.exists():
                old_raw=old.read_bytes();record=json.loads(sidecar.read_text())
                if record=={'url':job['url'],'sha256':_sha(old_raw)}:
                    _write(job['cache'],old_raw);_write(job['cache'].with_suffix(job['cache'].suffix+'.download.json'),_json(record))
        return {key:value for key,value in job.items() if key not in {'cache','relative'}}|{'raw':_download(job['url'],job['cache'])}
    with ThreadPoolExecutor(max_workers=4) as executor:
        sources=list(executor.map(fetch,jobs))
    backgrounds=[]
    for record in recipe['backgrounds']:
        # Validate network locations before attempting downloads.
        _safe_https(record['original_url'],{'upload.wikimedia.org'})
        raw=_download(record['original_url'],output/f"source/backgrounds/{record['key']}.jpg")
        if _sha(raw)!=record['sha256']:
            raise ValueError('Pinned background download hash mismatch')
        snapshot_path=output/f"source/backgrounds/{record['key']}.commons.json"
        if snapshot_path.exists() and _sha(snapshot_path.read_bytes())==record['license_snapshot_sha256']:
            snapshot=snapshot_path.read_bytes()
        else:
            snapshot=_json(record['license_snapshot'])
            if _sha(snapshot)!=record['license_snapshot_sha256']:
                raise ValueError('Pinned license snapshot metadata hash mismatch')
            _write(snapshot_path,snapshot)
        backgrounds.append({**record,'raw':raw,'license_snapshot_raw':snapshot})
    license_bytes=_download(f'{RAW_ROOT}/LICENCE.txt',output/'source/LICENCE.txt')
    report=prepare_sources(sources,backgrounds,output,catalog,license_bytes=license_bytes)
    validate_dataset(output);contact_sheet(output,sheet_path)
    return report


def main()->None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/pokemon-v3'))
    parser.add_argument('--catalog',type=Path,default=Path('data/catalog.json'))
    parser.add_argument('--background-sources',type=Path,default=Path('recipes/background-sources-v3.json'))
    parser.add_argument('--reuse',type=Path,default=Path('data/pokemon-v2'))
    parser.add_argument('--contact-sheet',type=Path,default=Path('runs/data-v3/contact-sheet.jpg'))
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    report=(validate_dataset(args.output) if args.verify_only else prepare_dataset(args.output,args.catalog,
       background_recipe=args.background_sources,sheet_path=args.contact_sheet,reuse=args.reuse))
    print(json.dumps({key:report[key] for key in ('source_images','background_source_images','prepared_variants','counts','background_counts','metadata_sha256')},indent=2))

if __name__=='__main__':main()
