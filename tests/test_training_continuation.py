import hashlib
import json
import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION
from pokemon_mosaic.train import TrainingConfig, training_identity, train


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.adapter = self.root/'pytorch_lora_weights.safetensors'
        self.adapter.write_bytes(b'our-trained-adapter')
        self.parent = {'status':'complete','model':MODEL_ID,'revision':MODEL_REVISION,
                       'config':{'rank':8},'adapter_sha256':hashlib.sha256(self.adapter.read_bytes()).hexdigest(),
                       'identity':'our-parent-training-identity','completed_steps':600}
        self.metadata = self.root/'metadata.jsonl'
        self.metadata.write_text('{"species":"charizard"}\n')
        self.write_parent()
    def tearDown(self):
        self.temp.cleanup()
    def write_parent(self):
        (self.root/'training.json').write_text(json.dumps(self.parent))
    def test_init_and_resume_are_mutually_exclusive_before_io(self):
        with self.assertRaisesRegex(ValueError,'exclusive'):
            train(self.root/'missing',self.root/'out',TrainingConfig(),
                  resume=self.root/'state.pt',init_adapter=self.adapter)
    def test_parent_metadata_hash_model_and_rank_are_required(self):
        from pokemon_mosaic.train import initialization_record
        record = initialization_record(self.root, TrainingConfig())
        self.assertEqual(record['adapter_sha256'],self.parent['adapter_sha256'])
        self.assertEqual(record['completed_steps'],600)
        for field,value in [('model','wrong-model'),('revision','wrong-revision'),('adapter_sha256','0'*64)]:
            original = self.parent[field]
            self.parent[field] = value
            self.write_parent()
            with self.subTest(field=field),self.assertRaises(ValueError):
                initialization_record(self.adapter,TrainingConfig())
            self.parent[field] = original
        self.write_parent()
        with self.assertRaisesRegex(ValueError,'rank'):
            initialization_record(self.adapter,TrainingConfig(rank=16))
    def test_initializer_identity_binds_hash_and_preserves_legacy(self):
        expected = hashlib.sha256(json.dumps({'config':asdict(TrainingConfig()),
            'metadata_sha256':hashlib.sha256(self.metadata.read_bytes()).hexdigest(),
            'model':MODEL_ID,'revision':MODEL_REVISION},sort_keys=True).encode()).hexdigest()
        self.assertEqual(training_identity(TrainingConfig(),self.metadata),expected)
        first = training_identity(TrainingConfig(),self.metadata,init_adapter_sha256='a'*64)
        self.assertNotEqual(first,expected)
        self.assertNotEqual(first,training_identity(TrainingConfig(),self.metadata,init_adapter_sha256='b'*64))
    def test_balanced_sampling_is_species_uniform_and_deterministic(self):
        from pokemon_mosaic.train import SpeciesBalancedSampler
        sampler = SpeciesBalancedSampler(['a']+['b']*9)
        def sample(seed):
            rng=random.Random(seed)
            indices=[sampler.choose(rng) for _ in range(2000)]
            return indices,sum(index==0 for index in indices)
        first,count=sample(8)
        self.assertEqual(first,sample(8)[0])
        self.assertGreater(count,850)
        self.assertLess(count,1150)
    def test_balanced_equal_classes_preserve_legacy_rng_trajectory(self):
        from pokemon_mosaic.train import SpeciesBalancedSampler
        sampler=SpeciesBalancedSampler(['a','a','b','b'])
        actual_rng,old_rng=random.Random(9),random.Random(9)
        self.assertEqual([sampler.choose(actual_rng) for _ in range(30)],
                         [old_rng.randrange(4) for _ in range(30)])

    def test_warm_start_resume_binds_recorded_parent_without_source_file(self):
        import torch
        from pokemon_mosaic.train import initialization_record, load_resume_state
        record = initialization_record(self.root,TrainingConfig())
        identity=training_identity(TrainingConfig(),self.metadata,init_adapter_sha256=record['adapter_sha256'])
        checkpoint=self.root/'state.pt'
        torch.save({'identity':identity,'initialization':record,'step':300},checkpoint)
        self.adapter.unlink()
        state=load_resume_state(checkpoint,TrainingConfig(),self.metadata)
        self.assertEqual(state['initialization']['adapter_sha256'],record['adapter_sha256'])
        with self.assertRaises(ValueError):
            load_resume_state(checkpoint,TrainingConfig(steps=900),self.metadata)

    def test_standard_diffusers_lora_weights_load_exactly_on_cpu(self):
        import torch
        from diffusers import StableDiffusionPipeline, UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig, get_peft_model_state_dict
        from pokemon_mosaic.train import load_initial_adapter_weights
        def model():
            unet=UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,
                down_block_types=('CrossAttnDownBlock2D',),up_block_types=('CrossAttnUpBlock2D',),
                block_out_channels=(32,),layers_per_block=1,cross_attention_dim=16,norm_num_groups=8)
            unet.requires_grad_(False)
            unet.add_adapter(LoraConfig(r=2,lora_alpha=2,target_modules=['to_k','to_q','to_v','to_out.0']))
            return unet
        source=model()
        expected=get_peft_model_state_dict(source)
        for key,value in expected.items():
            if 'lora_B' in key:
                value.fill_(.123)
        destination=self.root/'standard'
        StableDiffusionPipeline.save_lora_weights(destination,
            unet_lora_layers=convert_state_dict_to_diffusers(expected),safe_serialization=True)
        target=model()
        adapter_file=destination/'pytorch_lora_weights.safetensors'
        load_initial_adapter_weights(target,{'adapter_file':str(adapter_file),
            'adapter_sha256':hashlib.sha256(adapter_file.read_bytes()).hexdigest()})
        actual=get_peft_model_state_dict(target)
        self.assertEqual(set(actual),set(expected))
        self.assertTrue(all(torch.equal(actual[key],value) for key,value in expected.items()))

    def test_initializer_bytes_are_rechecked_immediately_before_loading(self):
        from pokemon_mosaic.train import initialization_record, load_initial_adapter_weights
        record=initialization_record(self.root,TrainingConfig())
        self.adapter.write_bytes(b'changed-after-initial-provenance-check')
        with self.assertRaisesRegex(ValueError,'SHA256'):
            load_initial_adapter_weights(object(),record)

    def test_legacy_unequal_species_checkpoint_cannot_silently_change_sampler(self):
        import torch
        from pokemon_mosaic.train import load_resume_state
        image=self.root/'image.png'
        image.write_bytes(b'fixture-image')
        rows=[{'file_name':'image.png','text':name,'species':name,
               'prepared_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
              for name in ['a','b','b']]
        self.metadata.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        legacy_identity=hashlib.sha256(json.dumps({'config':asdict(TrainingConfig()),
            'metadata_sha256':hashlib.sha256(self.metadata.read_bytes()).hexdigest(),
            'model':MODEL_ID,'revision':MODEL_REVISION},sort_keys=True).encode()).hexdigest()
        checkpoint=self.root/'old-unequal-state.pt'
        torch.save({'identity':legacy_identity,'step':100},checkpoint)
        with self.assertRaisesRegex(ValueError,'sampler'):
            load_resume_state(checkpoint,TrainingConfig(),self.metadata)
        self.assertNotEqual(training_identity(TrainingConfig(),self.metadata),legacy_identity)

    def test_chained_warm_start_accounts_for_all_parent_stages(self):
        from pokemon_mosaic.train import initialization_record, cumulative_training_steps
        first=initialization_record(self.root,TrainingConfig())
        self.assertEqual(first['cumulative_steps'],600)
        self.assertEqual(cumulative_training_steps(3900,first),4500)
        self.parent.update(completed_steps=3900,cumulative_steps=4500)
        self.write_parent()
        second=initialization_record(self.root,TrainingConfig())
        self.assertEqual(second['completed_steps'],3900)
        self.assertEqual(second['cumulative_steps'],4500)
        self.assertEqual(cumulative_training_steps(1800,second),6300)
        legacy=dict(first);legacy.pop('cumulative_steps')
        self.assertEqual(cumulative_training_steps(3900,legacy),4500)

    def test_parent_cumulative_steps_rejects_invalid_types_and_undercounts(self):
        from pokemon_mosaic.train import initialization_record
        for value in [True,None,'4500',4500.,599,-1]:
            self.parent['cumulative_steps']=value
            self.write_parent()
            with self.subTest(cumulative=value),self.assertRaisesRegex(ValueError,'cumulative'):
                initialization_record(self.root,TrainingConfig())

    def test_release_rejects_optional_cumulative_lineage_mismatch(self):
        from tests.test_release import fixture
        from pokemon_mosaic.release import load_release
        from pokemon_mosaic.core import file_sha256
        path=fixture(self.root)
        profile=json.loads(path.read_text())
        adapter=self.root/'models/v1/adapter.safetensors'
        adapter.parent.mkdir(parents=True)
        adapter.write_bytes(b'our-parent-4500')
        parent={'status':'complete','identity':'parent-4500','model':MODEL_ID,'revision':MODEL_REVISION,
                'config':{'rank':8},'completed_steps':3900,'cumulative_steps':4500,
                'adapter_sha256':file_sha256(adapter)}
        parent_path=adapter.parent/'training.json';parent_path.write_text(json.dumps(parent))
        profile.update(initial_adapter=adapter.relative_to(self.root).as_posix(),
                       initial_training_record=parent_path.relative_to(self.root).as_posix(),
                       initial_adapter_sha256=file_sha256(adapter),initial_training_record_sha256=file_sha256(parent_path))
        selected=self.root/profile['training_record'];training=json.loads(selected.read_text())
        training['initialization']={'adapter_sha256':file_sha256(adapter),'training_identity':'parent-4500',
            'model':MODEL_ID,'revision':MODEL_REVISION,'rank':8,'completed_steps':3900,'cumulative_steps':4500}
        def save():
            selected.write_text(json.dumps(training));profile['training_record_sha256']=file_sha256(selected)
            path.write_text(json.dumps(profile))
        save();load_release(path,root=self.root)
        training['initialization']['cumulative_steps']=3900
        save()
        with self.assertRaisesRegex(ValueError,'cumulative|initialization|parent'):
            load_release(path,root=self.root)
