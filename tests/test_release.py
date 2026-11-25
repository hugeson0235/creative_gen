"""Versioned release identity and evidence gates; all images use a CPU fake backend."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pokemon_mosaic.core import file_sha256, MODEL_ID, MODEL_REVISION
from pokemon_mosaic.prompts import resolve_prompts
from pokemon_mosaic.release import (BUNDLE_SOURCES, load_release, canonical_sha256, expected_tree,
    completed_run, generate_release, verify_release, validate_verification,
    figure_release, stage_release, bundle_release, generation_command)
from tests.test_generation import CATALOG, FakeBackend


def fixture(root):
    for relative, raw in [('models/v2/adapter.safetensors', b'new own weights'),
                          ('data/v2/metadata.jsonl', b'{"species":"charizard"}\n'),
                          ('data/v2/provenance.json', b'{"source":"fixture"}')]:
        path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    catalog = root/'data/catalog.json'; catalog.write_text(json.dumps(CATALOG))
    training = root/'models/v2/training.json'
    training.write_text(json.dumps({'status':'complete','model':MODEL_ID,'revision':MODEL_REVISION,
        'completed_steps':42,'config':{'steps':42,'rank':8},
        'adapter_sha256':file_sha256(root/'models/v2/adapter.safetensors'),
        'dataset_metadata_sha256':file_sha256(root/'data/v2/metadata.jsonl'),
        'dataset_provenance_sha256':file_sha256(root/'data/v2/provenance.json')}))
    profile = {'schema_version':2,'name':'gallery-v2','species':['charizard'],
        'methods':['bootstrap','guided'],'adapter':'models/v2/adapter.safetensors',
        'catalog':'data/catalog.json','training_record':'models/v2/training.json',
        'dataset_metadata':'data/v2/metadata.jsonl','dataset_provenance':'data/v2/provenance.json',
        'output_root':'artifacts/gallery-v2','report_root':'runs/gallery-v2',
        'figure':'docs/figures/gallery-v2.jpg','site_output':'web/dist/data',
        'config':{'grid':2,'child_grid':2,'tile_size':64,'steps':4,'max_nodes':2,'expansion_fraction':.25},
        'prompts':{'charizard':resolve_prompts('pokemon-v2',['charizard','charmeleon','charmander'])}}
    for key in ['adapter','catalog','training_record','dataset_metadata','dataset_provenance']:
        profile[key+'_sha256'] = file_sha256(root/profile[key])
    path = root/'recipes/gallery-v2.json'; path.parent.mkdir(); path.write_text(json.dumps(profile))
    return path


def generate_fixture(release):
    from pokemon_mosaic.generate import generate_mosaic
    for species, method in release.pairs():
        generate_mosaic(release.config(method),species,release.catalog,release.path('adapter'),
            release.run_path(species,method),backend=FakeBackend(),
            prompt_plan=release.data['prompts'][species],release_sha256=release.sha256)


def bundle_evidence_fixture(release,staged):
    for relative in BUNDLE_SOURCES:
        path=release.root/relative; path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists(): path.write_text('source fixture\n')
    qa=release.path('report_root')/'browser/report.json'; qa.parent.mkdir(parents=True)
    record={'release_sha256':release.sha256,'page_errors':[],
        'tested_pairs':[{'species':s,'method':m} for s,m in release.pairs()],
        'served_catalog':{'sha256':file_sha256(release.path('site_output')/'catalog.json'),'release_sha256':release.sha256},
        'served_manifests':{}}
    for entry in staged['gallery']:
        path=release.path('site_output')/entry['manifest']; manifest=json.loads(path.read_text())
        record['served_manifests'][f'{entry["species"]}/{entry["method"]}']={
            'sha256':file_sha256(path),'run_hash':manifest['run_hash'],'release_sha256':release.sha256}
    qa.write_text(json.dumps(record))
    return qa,record


def ancestor_fixture(root,recipe):
    data=json.loads(recipe.read_text())
    ancestor_adapter=root/'models/base-600/adapter.safetensors'; ancestor_adapter.parent.mkdir()
    ancestor_adapter.write_bytes(b'original 600-step own weights')
    ancestor={'status':'complete','identity':'baseline-600','model':MODEL_ID,'revision':MODEL_REVISION,
        'config':{'rank':8,'steps':600},'completed_steps':600,'adapter_sha256':file_sha256(ancestor_adapter)}
    ancestor_record=ancestor_adapter.parent/'training.json'; ancestor_record.write_text(json.dumps(ancestor))
    (ancestor_adapter.parent/'loss.jsonl').write_text('{"step":600,"loss":0.1}\n')
    initial_adapter=root/'models/parent-4500/adapter.safetensors'; initial_adapter.parent.mkdir()
    initial_adapter.write_bytes(b'continued 4500-step own weights')
    initial={'status':'complete','identity':'parent-4500','model':MODEL_ID,'revision':MODEL_REVISION,
        'config':{'rank':8,'steps':3900},'completed_steps':3900,'cumulative_steps':4500,
        'adapter_sha256':file_sha256(initial_adapter),'initialization':{
            'adapter_sha256':ancestor['adapter_sha256'],'training_identity':ancestor['identity'],
            'model':MODEL_ID,'revision':MODEL_REVISION,'rank':8,'completed_steps':600,'cumulative_steps':600}}
    initial_record=initial_adapter.parent/'training.json'; initial_record.write_text(json.dumps(initial))
    selected_path=root/data['training_record']; selected=json.loads(selected_path.read_text())
    selected.update(completed_steps=1800,cumulative_steps=6300,initialization={
        'adapter_sha256':initial['adapter_sha256'],'training_identity':initial['identity'],
        'model':MODEL_ID,'revision':MODEL_REVISION,'rank':8,'completed_steps':3900,'cumulative_steps':4500})
    selected['config']['steps']=1800; selected_path.write_text(json.dumps(selected))
    data['training_record_sha256']=file_sha256(selected_path)
    for key,path in [('initial_adapter',initial_adapter),('initial_training_record',initial_record),
                     ('ancestor_adapter',ancestor_adapter),('ancestor_training_record',ancestor_record)]:
        data[key]=path.relative_to(root).as_posix(); data[key+'_sha256']=file_sha256(path)
    recipe.write_text(json.dumps(data))
    return data,ancestor_record,initial_record


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(); self.root=Path(self.temporary.name)
        self.recipe=fixture(self.root)
    def tearDown(self): self.temporary.cleanup()
    def load(self): return load_release(self.recipe,root=self.root)
    def test_canonical_recipe_hash_and_source_identity(self):
        release=self.load(); data=json.loads(self.recipe.read_text())
        self.assertEqual(release.sha256,canonical_sha256(data))
        self.recipe.write_text(json.dumps(data,sort_keys=True,indent=4))
        self.assertEqual(self.load().sha256,release.sha256)
        (self.root/data['adapter']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'hash'): self.load()
    def test_outside_paths_and_mismatched_training_evidence_are_rejected(self):
        data=json.loads(self.recipe.read_text()); data['catalog']='../outside.json'
        self.recipe.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'path|project'): self.load()
        self.recipe=fixture_again(self.root,self.recipe)
        data=json.loads(self.recipe.read_text()); training=self.root/data['training_record']
        record=json.loads(training.read_text()); record['adapter_sha256']='0'*64
        training.write_text(json.dumps(record)); data['training_record_sha256']=file_sha256(training)
        self.recipe.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'training|adapter'): self.load()
    def test_expected_tree_respects_budget_and_base_stage(self):
        release=self.load(); tree=expected_tree(release,'charizard','bootstrap')
        self.assertEqual((len(tree),sum(row['tiles'] for row in tree.values())),(2,8))
        self.assertEqual(tree['root']['selected_tiles'],[[int(part) for part in next(key for key in tree if key!='root').split('-')[1:]]])
        base=expected_tree(release,'charmander','bootstrap')
        self.assertEqual((len(base),base['root']['tiles']),(1,0))
    def test_selected_model_and_rank_are_validated_beyond_file_hashes(self):
        data=json.loads(self.recipe.read_text()); path=self.root/data['training_record']; original=json.loads(path.read_text())
        for key,value in [('model','wrong-base'),('revision','wrong-revision'),('config',{'steps':42,'rank':None})]:
            record=dict(original); record[key]=value; path.write_text(json.dumps(record))
            data['training_record_sha256']=file_sha256(path); self.recipe.write_text(json.dumps(data))
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'model|revision|rank'): self.load()
    def test_warm_start_sources_must_match_recorded_initialization(self):
        data=json.loads(self.recipe.read_text()); adapter=self.root/'models/v1/adapter.safetensors'
        adapter.parent.mkdir(); adapter.write_bytes(b'original own weights')
        parent={'status':'complete','identity':'parent-600','completed_steps':600,'model':MODEL_ID,
                'revision':MODEL_REVISION,'config':{'rank':8},'adapter_sha256':file_sha256(adapter)}
        parent_path=adapter.parent/'training.json'; parent_path.write_text(json.dumps(parent))
        data.update(initial_adapter=adapter.relative_to(self.root).as_posix(),
                    initial_training_record=parent_path.relative_to(self.root).as_posix(),
                    initial_adapter_sha256=file_sha256(adapter),initial_training_record_sha256=file_sha256(parent_path))
        selected=self.root/data['training_record']; record=json.loads(selected.read_text())
        record['initialization']={'adapter_sha256':parent['adapter_sha256'],'training_identity':'parent-600',
            'model':MODEL_ID,'revision':MODEL_REVISION,'rank':8,'completed_steps':600}
        selected.write_text(json.dumps(record)); data['training_record_sha256']=file_sha256(selected)
        self.recipe.write_text(json.dumps(data)); self.load()
        parent['identity']='different-parent'; parent_path.write_text(json.dumps(parent))
        data['initial_training_record_sha256']=file_sha256(parent_path); self.recipe.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'initialization|parent'): self.load()
    def test_completed_outputs_skip_but_missing_asset_requests_resume(self):
        release=self.load(); generate_fixture(release)
        with patch('pokemon_mosaic.release.subprocess.Popen',side_effect=AssertionError('GPU must not run')):
            self.assertEqual(len(generate_release(release)),2)
        manifest=completed_run(release,'charizard','bootstrap')
        image=release.run_path('charizard','bootstrap')/manifest['nodes']['root']['tiles'][0]['image']
        image.unlink()
        self.assertIsNone(completed_run(release,'charizard','bootstrap'))
    def test_changed_recipe_rejects_existing_runs_instead_of_overwriting(self):
        release=self.load(); generate_fixture(release)
        data=json.loads(self.recipe.read_text()); data['config']['strength']=.8
        self.recipe.write_text(json.dumps(data)); changed=self.load()
        with self.assertRaisesRegex(ValueError,'recipe|identity|configuration'):
            completed_run(changed,'charizard','bootstrap')
    def test_incomplete_tree_cannot_be_counted_as_complete(self):
        release=self.load(); generate_fixture(release)
        path=release.run_path('charizard','bootstrap')/'manifest.json'
        manifest=json.loads(path.read_text()); outer=manifest['nodes']['root']
        outer['selected_tiles']=[]
        for tile in outer['tiles']: tile['child_id']=None
        manifest['nodes']={'root':outer}; path.write_text(json.dumps(manifest))
        self.assertIsNone(completed_run(release,'charizard','bootstrap'))
    def test_verification_binds_full_source_manifests_and_run_files(self):
        release=self.load(); generate_fixture(release); report=verify_release(release)
        self.assertEqual((report['total_nodes'],report['total_tiles']),(4,16))
        self.assertEqual(report['release_sha256'],release.sha256)
        validate_verification(release)
        path=release.run_path('charizard','guided')/'run.json'
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'evidence|hash|stale'): validate_verification(release)
    def test_figure_staging_and_safe_bundle_bind_current_evidence(self):
        release=self.load(); generate_fixture(release); verify_release(release)
        figure_release(release,panel_size=128)
        staged=stage_release(release)
        self.assertEqual(staged['release_sha256'],release.sha256)
        qa,qa_record=bundle_evidence_fixture(release,staged)
        for relative in ['data/v2/images/source.png','models/v2/checkpoint-00042/state.pt','.env','web/.openai/hosting.json']:
            path=self.root/relative; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(b'excluded')
        output=self.root/'deliverables/gallery-v2-research.zip'
        first=bundle_release(release,output=output); raw=output.read_bytes()
        self.assertEqual(bundle_release(release,output=output)['sha256'],first['sha256'])
        self.assertEqual(raw,output.read_bytes())
        with zipfile.ZipFile(output) as archive:
            self.assertIn('models/v2/adapter.safetensors',archive.namelist())
            self.assertIn('recipes/checkpoint-panel-v2.json',archive.namelist())
            self.assertFalse(any('/images/' in n or any(part.startswith('checkpoint-') for part in Path(n).parts[:-1]) or '.openai' in n or n=='.env' for n in archive.namelist()))
        original_qa=qa.read_text()
        qa_record['served_manifests']['charizard/bootstrap']['run_hash']='wrong-served-run'
        qa.write_text(json.dumps(qa_record))
        with self.assertRaisesRegex(ValueError,'[Bb]rowser|served'): bundle_release(release,output=output)
        qa.write_text(original_qa)
        release.path('figure').write_bytes(b'changed figure')
        with self.assertRaisesRegex(ValueError,'[Ff]igure|provenance'): bundle_release(release,output=output)
    def test_generation_command_binds_resolved_prompts_and_release(self):
        release=self.load(); command=generation_command(release,'charizard','guided')
        self.assertIn('--release-sha256',command); self.assertIn(release.sha256,command)
        self.assertIn('--prompt-plan',command); self.assertIn('--child-grid',command)
    def test_extracted_bundle_can_regenerate_and_restage_its_active_gallery(self):
        release=self.load(); generate_fixture(release); verify_release(release)
        figure_release(release,panel_size=128); staged=stage_release(release)
        bundle_evidence_fixture(release,staged)
        output=self.root/'deliverables/gallery-v2-research.zip'
        bundle_release(release,output=output)
        extracted=self.root/'extracted'
        with zipfile.ZipFile(output) as archive: archive.extractall(extracted)
        restored=load_release(extracted/'recipes/gallery-v2.json',root=extracted)
        # The archive deliberately excludes image/latent assets. Recreate them
        # with the CPU backend, then exercise the production staging guard.
        generate_fixture(restored)
        result=stage_release(restored)
        self.assertEqual(len(result['gallery']),len(restored.pairs()))
        self.assertTrue((restored.path('site_output')/'.generated-gallery').is_file())
    def test_bundle_rejects_an_unrecognized_staging_ownership_marker(self):
        release=self.load(); generate_fixture(release); verify_release(release)
        figure_release(release,panel_size=128); staged=stage_release(release)
        bundle_evidence_fixture(release,staged)
        (release.path('site_output')/'.generated-gallery').write_text('unrecognized directory owner\n')
        with self.assertRaisesRegex(ValueError,'ownership marker'):
            bundle_release(release)
    def test_optional_ancestor_sources_are_bound_and_packaged(self):
        data,ancestor_path,_=ancestor_fixture(self.root,self.recipe)
        release=self.load(); generate_fixture(release); report=verify_release(release)
        self.assertEqual(report['sources']['ancestor_adapter']['sha256'],data['ancestor_adapter_sha256'])
        figure_release(release,panel_size=128); staged=stage_release(release)
        bundle_evidence_fixture(release,staged)
        output=self.root/'deliverables/ancestor-research.zip'; bundle_release(release,output=output)
        with zipfile.ZipFile(output) as archive:
            for key in ('ancestor_adapter','ancestor_training_record','initial_adapter','initial_training_record'):
                self.assertIn(data[key],archive.namelist())
            self.assertIn((ancestor_path.parent/'loss.jsonl').relative_to(self.root).as_posix(),archive.namelist())
        (self.root/data['ancestor_adapter']).write_bytes(b'changed ancestor weights')
        with self.assertRaisesRegex(ValueError,'hash'): self.load()
    def test_ancestor_requires_both_sources_and_the_immediate_parent(self):
        data,_,_=ancestor_fixture(self.root,self.recipe)
        for keys in [('ancestor_adapter',),('ancestor_training_record',),('initial_adapter','initial_training_record')]:
            modified=dict(data)
            for key in keys: modified.pop(key); modified.pop(key+'_sha256')
            self.recipe.write_text(json.dumps(modified))
            with self.subTest(missing=keys),self.assertRaisesRegex(ValueError,'(?i)ancestor|initial|parent'): self.load()
    def test_ancestor_must_match_the_immediate_parents_recorded_initialization(self):
        data,_,parent_path=ancestor_fixture(self.root,self.recipe)
        original=json.loads(parent_path.read_text())
        mutations={'adapter_sha256':'0'*64,'training_identity':'unrelated','model':'other-model',
            'revision':'other-revision','rank':4,'completed_steps':599,'cumulative_steps':599}
        for key,value in mutations.items():
            record=json.loads(json.dumps(original)); record['initialization'][key]=value
            parent_path.write_text(json.dumps(record)); data['initial_training_record_sha256']=file_sha256(parent_path)
            self.recipe.write_text(json.dumps(data))
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'(?i)ancestor|initialization|cumulative'): self.load()
    def test_ancestor_record_requires_complete_matching_approved_weights(self):
        data,path,_=ancestor_fixture(self.root,self.recipe); original=json.loads(path.read_text())
        for key,value in [('status','training'),('adapter_sha256','0'*64),('model','other-model'),
                          ('revision','other-revision'),('config',{'rank':4,'steps':600}),
                          ('completed_steps',None),('cumulative_steps',599)]:
            record=dict(original); record[key]=value; path.write_text(json.dumps(record))
            data['ancestor_training_record_sha256']=file_sha256(path); self.recipe.write_text(json.dumps(data))
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'(?i)ancestor|initialization|cumulative'): self.load()


def fixture_again(root,path):
    # Restore the fixture without replacing its intentionally existing directory.
    path.unlink(); path.parent.rmdir()
    return fixture(root)


if __name__=='__main__': unittest.main()
