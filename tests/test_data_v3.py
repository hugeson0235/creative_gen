import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from pokemon_mosaic.data_v3 import (BACKGROUND_KEYS, FAMILIES, SUBJECT_FRACTIONS,
    composite_context, contextual_caption, prepare_sources, select_species, validate_dataset)

CHAINS = [
 [(1,'bulbasaur'),(2,'ivysaur'),(3,'venusaur')],
 [(4,'charmander'),(5,'charmeleon'),(6,'charizard')],
 [(7,'squirtle'),(8,'wartortle'),(9,'blastoise')],
 [(10,'caterpie'),(11,'metapod'),(12,'butterfree')],
 [(13,'weedle'),(14,'kakuna'),(15,'beedrill')],
 [(16,'pidgey'),(17,'pidgeotto'),(18,'pidgeot')],
 [(43,'oddish'),(44,'gloom'),(45,'vileplume')],
 [(60,'poliwag'),(61,'poliwhirl'),(62,'poliwrath')],
 [(63,'abra'),(64,'kadabra'),(65,'alakazam')],
 [(69,'bellsprout'),(70,'weepinbell'),(71,'victreebel')],
 [(92,'gastly'),(93,'haunter'),(94,'gengar')],
 [(147,'dratini'),(148,'dragonair'),(149,'dragonite')],
]

def catalog_fixture():
    rows=[]
    for chain in CHAINS:
        parent=None
        for number,name in chain:
            rows.append({'id':number,'name':name,'display_name':name.title(),'predecessor':parent})
            parent=name
    return {'species':rows}

def png(image):
    stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()

def source_fixture():
    rows=[]
    for entry in catalog_fixture()['species']:
        for family in FAMILIES:
            raw=(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><rect x="3" y="3" width="10" height="10" fill="#d22d0c"/></svg>' if family=='dream-world'
                 else png(Image.new('RGBA',(16,16),(0,0,0,0))))
            if family!='dream-world':
                image=Image.new('RGBA',(16,16),(0,0,0,0));image.paste((210,45,12,255),(3,3,13,13));raw=png(image)
            rows.append({'species':entry['name'],'id':entry['id'],'family':family,
                'url':f'https://raw.githubusercontent.com/PokeAPI/sprites/pinned/{family}/{entry["id"]}','raw':raw})
    return rows

def background_fixture():
    result=[]
    for index,key in enumerate(BACKGROUND_KEYS):
        image=Image.new('RGB',(64,48))
        image.putdata([((x*4+index*3)%256,y*5,(x+y+index)*2%256) for y in range(48) for x in range(64)])
        raw=png(image)
        result.append({'key':key,'description':f'{key} with varied ground and distant scenery',
          'source_page':f'https://commons.wikimedia.org/wiki/File:{key}.png',
          'source_page_revision':f'https://commons.wikimedia.org/w/index.php?title=File:{key}.png&oldid={100+index}',
          'author':'Fixture author','license':'CC0-1.0',
          'license_url':'https://creativecommons.org/publicdomain/zero/1.0/',
          'original_url':f'https://upload.wikimedia.org/wikipedia/commons/a/ab/{key}.png',
          'sha256':hashlib.sha256(raw).hexdigest(),'raw':raw})
    return result

class ContextualDataTests(unittest.TestCase):
    def test_caption_keeps_species_features_and_scene_without_redundant_prefix(self):
        self.assertEqual(contextual_caption("charmeleon", "a red lizard with a flaming tail", "a rocky coast with blue water"),
            "Full body charmeleon, Pokemon, a red lizard with a flaming tail, in a rocky coast with blue water, natural colors.")

    def test_selection_contains_all_stages_of_twelve_lines(self):
        self.assertEqual(len(select_species(catalog_fixture())),36)
        damaged=catalog_fixture();damaged['species']=[r for r in damaged['species'] if r['name']!='kakuna']
        with self.assertRaises(ValueError):select_species(damaged)

    def test_context_preserves_complete_foreground_hue_and_exact_mask_alignment(self):
        source=Image.new('RGBA',(20,12),(0,0,0,0));source.paste((210,45,12,255),(2,2,18,10))
        background=Image.new('RGB',(80,60));background.putdata([(x*3,y*4,80) for y in range(60) for x in range(80)])
        image,mask,details=composite_context(source,background,subject_fraction=.6,key='charizard-home-forest',size=100)
        self.assertEqual((image.mode,mask.mode),('RGB','L'));self.assertEqual(image.size,mask.size)
        x0,y0,x1,y1=mask.getbbox();self.assertGreater(x0,0);self.assertLess(x1,100);self.assertGreater(y0,0);self.assertLess(y1,100)
        self.assertEqual(max(x1-x0,y1-y0),60)
        opaque=[rgb for rgb,alpha in zip(image.getdata(),mask.getdata()) if alpha==255]
        self.assertTrue(opaque);self.assertEqual(set(opaque),{(210,45,12)})
        self.assertEqual(details['subject_fraction'],.6)
        self.assertGreater(len(set(rgb for rgb,alpha in zip(image.getdata(),mask.getdata()) if alpha==0)),100)
        repeat=composite_context(source,background,subject_fraction=.6,key='charizard-home-forest',size=100)
        self.assertEqual(image.tobytes(),repeat[0].tobytes());self.assertEqual(mask.tobytes(),repeat[1].tobytes())

    def test_balanced_composites_have_masks_captions_hashes_and_validated_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            report=prepare_sources(source_fixture(),background_fixture(),root,catalog_fixture(),license_bytes=b'fixture license',size=32)
            rows=[json.loads(line) for line in (root/'metadata.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),1296);self.assertEqual(report['source_images'],108)
            self.assertEqual(set(report['counts'].values()),{36})
            self.assertEqual(set(report['background_counts'].values()),{216})
            self.assertEqual(set(report['subject_fraction_counts'].values()),{648})
            self.assertEqual(set(SUBJECT_FRACTIONS),{.45,.6})
            for row in rows[:12]:
                self.assertIn(row['background_description'],row['text'])
                self.assertNotIn('plain solid',row['text'])
                with Image.open(root/row['foreground_mask_file_name']) as mask:
                    self.assertEqual(mask.mode,'L');self.assertEqual(mask.size,(32,32))
                self.assertEqual(hashlib.sha256((root/row['foreground_mask_file_name']).read_bytes()).hexdigest(),row['foreground_mask_sha256'])
                self.assertEqual(hashlib.sha256((root/row['file_name']).read_bytes()).hexdigest(),row['prepared_sha256'])
            self.assertEqual(validate_dataset(root)['prepared_variants'],1296)
            (root/rows[0]['foreground_mask_file_name']).write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError,'mask|hash'):validate_dataset(root)

    def test_source_order_does_not_change_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            first,second=Path(temporary)/'a',Path(temporary)/'b'
            sources,backgrounds=source_fixture(),background_fixture()
            a=prepare_sources(sources,backgrounds,first,catalog_fixture(),license_bytes=b'license',size=32)
            b=prepare_sources(sources[::-1],backgrounds[::-1],second,catalog_fixture(),license_bytes=b'license',size=32)
            self.assertEqual(a,b);self.assertEqual((first/'metadata.jsonl').read_bytes(),(second/'metadata.jsonl').read_bytes())
            self.assertFalse(a['flips_counted_as_examples']);self.assertFalse(a['learned_preprocessing'])

    def test_missing_mutated_and_unsafe_backgrounds_rejected_before_writes(self):
        for mutation in ('missing','hash','unsafe','license','flat'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as temporary:
                backgrounds=background_fixture()
                if mutation=='missing':backgrounds.pop()
                if mutation=='hash':backgrounds[0]['sha256']='0'*64
                if mutation=='unsafe':backgrounds[0]['original_url']='file:///etc/passwd'
                if mutation=='license':backgrounds[0]['license']='unknown'
                if mutation=='flat':
                    backgrounds[0]['raw']=png(Image.new('RGB',(64,48),'gray'))
                    backgrounds[0]['sha256']=hashlib.sha256(backgrounds[0]['raw']).hexdigest()
                with self.assertRaises(ValueError):prepare_sources(source_fixture(),backgrounds,Path(temporary),catalog_fixture(),license_bytes=b'license',size=32)
                self.assertFalse((Path(temporary)/'metadata.jsonl').exists())

if __name__=='__main__':unittest.main()
