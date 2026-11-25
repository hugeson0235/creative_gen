"""Matched panel comparisons require actual sampling/coverage evidence."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from pokemon_mosaic.contextual import FEATURES_V3
from pokemon_mosaic.core import MosaicConfig, file_sha256
from scripts.assess_contextual_panels import assess


class ContextualAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.directories = [self.root/'baseline', self.root/'continued']
        self.records = []
        literals = [{'id':name,'species':name,'prompt':f'Full body {name} in a forest','seed':3031}
                    for name in FEATURES_V3]
        config = asdict(MosaicConfig(grid=1,tile_size=64,max_nodes=1,expansion_fraction=0))
        for index,directory in enumerate(self.directories):
            directory.mkdir()
            recipe = {'schema_version':1,'sampling_recipe_version':1,'config':config,
                      'negative_prompt':'text, cropped','panel_sha256':'a'*64,
                      'adapter_sha256':str(index+1)*64,'samples':copy.deepcopy(literals)}
            record = {'schema_version':1,'complete':True,'recipe':recipe,'samples':[],
                      'elapsed_seconds':10+index}
            for sample in literals:
                path = directory/(sample['id']+'.png')
                Image.new('RGB',(64,64),(20+index,80,140)).save(path)
                record['samples'].append({**sample,'image':path.name,'image_sha256':file_sha256(path),
                    'latent_sha256':'b'*64,'width':64,'height':64,'elapsed_seconds':.1+index})
            self.records.append(record)
            self.save(index)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self,index=1,*,resign=True):
        record = self.records[index]
        if resign:
            record['recipe_hash'] = hashlib.sha256(json.dumps(record['recipe'],sort_keys=True).encode()).hexdigest()
        (self.directories[index]/'panel.json').write_text(json.dumps(record))

    def reject(self,label):
        self.save()
        output = self.root/label
        with self.assertRaises(ValueError):
            assess(self.directories,output)
        self.assertFalse(list(output.glob('*.jpg')),'Invalid comparisons must not leave figures')
        self.assertFalse((output/'texture-metrics.json').exists())

    def test_matched_panels_allow_different_adapter_outputs_and_timings(self):
        report = assess(self.directories,self.root/'valid')
        self.assertEqual(len(report['panels']),2)
        self.assertEqual([len(row['samples']) for row in report['panels']],[36,36])
        self.assertNotEqual(report['panels'][0]['adapter_sha256'],report['panels'][1]['adapter_sha256'])
        self.assertTrue((self.root/'valid/roots.jpg').is_file())

    def test_all_sampling_controls_and_negative_prompt_must_match(self):
        original = copy.deepcopy(self.records[1])
        for key,value in [('steps',31),('guidance',8.),('tile_size',128),('seed',77),('strength',.9)]:
            self.records[1] = copy.deepcopy(original)
            self.records[1]['recipe']['config'][key] = value
            with self.subTest(control=key):
                self.reject('config-'+key)
        self.records[1] = copy.deepcopy(original)
        self.records[1]['recipe']['negative_prompt'] = 'different literal negative'
        self.reject('negative')

    def test_same_panel_pointer_cannot_hide_changed_literal_metadata_or_order(self):
        original = copy.deepcopy(self.records[1])
        for key,value in [('prompt','A changed scene'),('seed',909),('species','different-species')]:
            self.records[1] = copy.deepcopy(original)
            self.records[1]['recipe']['samples'][0][key] = value
            self.records[1]['samples'][0][key] = value
            with self.subTest(field=key):
                self.reject('literal-'+key)
        self.records[1] = copy.deepcopy(original)
        self.records[1]['recipe']['samples'].reverse()
        self.records[1]['samples'].reverse()
        self.reject('literal-order')

    def test_manifest_must_cover_recipe_once_in_order_with_exact_literals(self):
        original = copy.deepcopy(self.records[1])
        variants = {'dropped':lambda rows:rows.pop(0),
                    'duplicate':lambda rows:rows.append(copy.deepcopy(rows[0])),
                    'wrong-prompt':lambda rows:rows[0].update(prompt='Altered output evidence'),
                    'wrong-seed':lambda rows:rows[0].update(seed=9),
                    'wrong-metadata':lambda rows:rows[0].update(species='other'),
                    'reordered':lambda rows:rows.reverse()}
        for name,mutate in variants.items():
            self.records[1] = copy.deepcopy(original)
            mutate(self.records[1]['samples'])
            with self.subTest(mutation=name):
                self.reject(name)

    def test_recipe_integrity_complete_configuration_and_versions_are_checked(self):
        original = copy.deepcopy(self.records[1])
        variants = {
            'missing-config':lambda r:r['recipe']['config'].pop('strength'),
            'bad-config':lambda r:r['recipe']['config'].update(steps=0),
            'record-schema':lambda r:r.update(schema_version=2),
            'recipe-schema':lambda r:r['recipe'].update(schema_version=2),
            'recipe-version':lambda r:r['recipe'].update(sampling_recipe_version=2),
            'duplicate-recipe':lambda r:r['recipe']['samples'].append(copy.deepcopy(r['recipe']['samples'][0])),
            'not-complete':lambda r:r.update(complete=False),
        }
        for name,mutate in variants.items():
            self.records[1] = copy.deepcopy(original)
            mutate(self.records[1])
            with self.subTest(mutation=name):
                self.reject(name)
        self.records[1] = copy.deepcopy(original)
        self.records[1]['recipe']['adapter_sha256'] = 'c'*64
        self.save(resign=False)
        with self.assertRaisesRegex(ValueError,'recipe|hash|identity'):
            assess(self.directories,self.root/'stale-recipe')

    def test_native_dimensions_and_recorded_dimensions_must_match(self):
        record = self.records[1]
        path = self.directories[1]/record['samples'][0]['image']
        Image.new('RGB',(32,64),'blue').save(path)
        record['samples'][0].update(image_sha256=file_sha256(path),width=32,height=64)
        self.reject('wrong-native-size')
        Image.new('RGB',(64,64),'blue').save(path)
        record['samples'][0].update(image_sha256=file_sha256(path),width=512,height=512)
        self.reject('wrong-recorded-size')

    def test_manifest_seed_type_cannot_coerce_to_the_literal_integer(self):
        for index,record in enumerate(self.records):
            record['recipe']['samples'][0]['seed'] = 1
            record['samples'][0]['seed'] = 1
            self.save(index)
        self.records[1]['samples'][0]['seed'] = True
        self.reject('coerced-literal')

    def test_image_hash_and_safe_generated_filename_are_required(self):
        first = self.records[1]['samples'][0]
        first['image_sha256'] = '0'*64
        self.reject('image-hash')
        outside = self.root/'outside.png'
        Image.new('RGB',(64,64),'red').save(outside)
        first.update(image='../outside.png',image_sha256=file_sha256(outside))
        self.reject('unsafe-image')

    def test_no_panels_is_rejected(self):
        with self.assertRaises(ValueError):
            assess([],self.root/'empty')


if __name__ == '__main__':
    unittest.main()
