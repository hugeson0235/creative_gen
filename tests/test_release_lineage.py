"""Complete warm-start chains and their immutable, reproducible evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from pokemon_mosaic.core import MODEL_ID, MODEL_REVISION, file_sha256
from pokemon_mosaic.release import (load_release, verify_release, validate_verification,
    figure_release, stage_release, bundle_release, BUNDLE_SOURCES)
from tests.test_release import fixture, generate_fixture, bundle_evidence_fixture


def lineage_fixture(root, *, steps=(600, 3900, 1800, 6000, 1200)):
    recipe = fixture(root)
    data = json.loads(recipe.read_text())
    entries, records = [], []
    cumulative = 0
    for index, completed in enumerate(steps):
        directory = root / f'models/stage-{index}'
        directory.mkdir()
        adapter = directory / 'adapter.safetensors'
        adapter.write_bytes(f'our real CPU-fixture stage {index} weights'.encode())
        cumulative += completed
        record = {'status': 'complete', 'identity': hashlib.sha256(f'training-{index}'.encode()).hexdigest(),
                  'model': MODEL_ID, 'revision': MODEL_REVISION,
                  'config': {'rank': 8, 'steps': completed}, 'completed_steps': completed,
                  'adapter_sha256': file_sha256(adapter)}
        if index:
            previous = records[-1]
            record.update(cumulative_steps=cumulative, initialization={
                'adapter_sha256': previous['adapter_sha256'], 'training_identity': previous['identity'],
                'model': MODEL_ID, 'revision': MODEL_REVISION, 'rank': 8,
                'completed_steps': previous['completed_steps']})
            # Match the real 4500-stage initializer's pre-cumulative metadata.
            if index > 1:
                record['initialization']['cumulative_steps'] = previous['cumulative_steps']
        training = directory / 'training.json'
        training.write_text(json.dumps(record))
        loss = directory / 'loss.jsonl'
        loss.write_text(json.dumps({'step': completed, 'loss': .1}) + '\n')
        entries.append({'adapter': adapter.relative_to(root).as_posix(), 'adapter_sha256': file_sha256(adapter),
                        'training_record': training.relative_to(root).as_posix(),
                        'training_record_sha256': file_sha256(training)})
        records.append(record)
    selected, record = entries[-1], records[-1]
    record.update(dataset_metadata_sha256=data['dataset_metadata_sha256'],
                  dataset_provenance_sha256=data['dataset_provenance_sha256'])
    selected_path = root / selected['training_record']
    selected_path.write_text(json.dumps(record))
    selected['training_record_sha256'] = file_sha256(selected_path)
    data.update(selected)
    data['name'] = 'gallery-v3'
    data['lineage'] = list(reversed(entries[:-1]))
    data['evidence_files'] = {str(Path(entry['training_record']).parent / 'loss.jsonl'):
                              file_sha256(root / Path(entry['training_record']).parent / 'loss.jsonl')
                              for entry in entries}
    recipe.write_text(json.dumps(data))
    return recipe, data


class ReleaseLineageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.recipe, self.data = lineage_fixture(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        self.recipe.write_text(json.dumps(self.data))

    def load(self):
        return load_release(self.recipe, root=self.root)

    def valid_load(self):
        try:
            return self.load()
        except (ValueError, FileNotFoundError) as error:
            self.fail(f'A complete valid lineage was rejected: {error}')

    def change_record(self, entry, mutate):
        path = self.root / entry['training_record']
        value = json.loads(path.read_text())
        mutate(value)
        path.write_text(json.dumps(value))
        entry['training_record_sha256'] = file_sha256(path)
        self.save()

    def test_complete_five_stage_chain_accepts_actual_legacy_cumulative_fields(self):
        release = self.valid_load()
        self.assertEqual(len(release.data['lineage']), 4)
        selected = json.loads(release.path('training_record').read_text())
        self.assertEqual(selected['cumulative_steps'], 13500)

    def test_lineage_requires_a_list_and_explicit_complete_entry_fields(self):
        for value in [None, {}, 'parents', [None], [{}],
                      [{**self.data['lineage'][0], 'undocumented': 'field'}]]:
            self.data['lineage'] = value
            self.save()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load()

    def test_selected_record_rejects_malformed_configuration_and_step_types(self):
        path = self.root / self.data['training_record']
        original = path.read_text()
        for field, value in [('completed_steps', None), ('config', []), ('config', None)]:
            path.write_text(original)
            self.change_record(self.data, lambda record: record.__setitem__(field, value))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.load()

    def test_omitted_reordered_duplicate_or_truncated_stages_are_rejected(self):
        original = list(self.data['lineage'])
        variants = [original[1:], original[:-1], original[:1] + original[2:],
                    list(reversed(original)), original + [original[-1]], []]
        for chain in variants:
            self.data['lineage'] = chain
            self.save()
            with self.subTest(chain=chain), self.assertRaises(ValueError):
                self.load()

    def test_generic_and_legacy_lineage_formats_cannot_be_mixed(self):
        for key in ['initial_adapter', 'initial_training_record', 'ancestor_adapter', 'ancestor_training_record']:
            self.data[key] = self.data['lineage'][0]['adapter']
            self.save()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'mix|format|lineage'):
                self.load()
            self.data.pop(key)

    def test_every_link_binds_actual_parent_identity_model_revision_rank_and_steps(self):
        entry = self.data['lineage'][0]
        path = self.root / entry['training_record']
        original = path.read_text()
        mutations = {'adapter_sha256': '0' * 64, 'training_identity': 'different-parent',
                     'model': 'other-model', 'revision': 'other-revision', 'rank': 4,
                     'completed_steps': 42, 'cumulative_steps': 42}
        for field, value in mutations.items():
            path.write_text(original)
            self.change_record(entry, lambda record: record['initialization'].__setitem__(field, value))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load()

    def test_all_records_require_complete_positive_steps_config_and_matching_cumulative_totals(self):
        entry = self.data['lineage'][1]
        path = self.root / entry['training_record']
        original = path.read_text()
        mutations = [('status', 'training'), ('completed_steps', True), ('completed_steps', 0),
                     ('cumulative_steps', True), ('cumulative_steps', 4501), ('identity', ''),
                     ('model', 'wrong'), ('revision', 'wrong'), ('config', {'steps': 99, 'rank': 8})]
        for field, value in mutations:
            path.write_text(original)
            self.change_record(entry, lambda record: record.__setitem__(field, value))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.load()

    def test_base_must_terminate_chain_and_have_its_own_step_total(self):
        entry = self.data['lineage'][-1]
        self.change_record(entry, lambda record: record.update(cumulative_steps=601))
        with self.assertRaisesRegex(ValueError, 'cumulative|lineage|step'):
            self.load()

    def test_extra_ancestor_after_noninitialized_selected_model_is_rejected(self):
        self.change_record(self.data, lambda record: record.update(initialization=None,
                                                                  cumulative_steps=record['completed_steps']))
        with self.assertRaisesRegex(ValueError, 'lineage|ancestor|initialization'):
            self.load()

    def test_lineage_entries_are_explicit_and_reject_unsafe_missing_or_mutated_sources(self):
        original = json.loads(json.dumps(self.data['lineage']))
        mutations = [('adapter', '../outside'), ('training_record', '/tmp/outside'),
                     ('adapter', 'models/missing.safetensors'), ('adapter_sha256', '0' * 64),
                     ('training_record_sha256', '0' * 64)]
        for key, value in mutations:
            self.data['lineage'] = json.loads(json.dumps(original))
            self.data['lineage'][0][key] = value
            self.save()
            with self.subTest(key=key, value=value), self.assertRaises((ValueError, FileNotFoundError)):
                self.load()
        self.data['lineage'] = original
        entry = self.data['lineage'][0]
        path = self.root / entry['adapter']
        path.unlink(); path.symlink_to(self.root / original[1]['adapter'])
        self.save()
        with self.assertRaisesRegex(ValueError, '[Ss]ymlink'):
            self.load()

    def test_lineage_requires_an_explicit_sha_bound_loss_for_every_ancestor(self):
        entry = self.data['lineage'][0]
        loss = str(Path(entry['training_record']).parent / 'loss.jsonl')
        self.data['evidence_files'].pop(loss)
        self.save()
        with self.assertRaisesRegex(ValueError, 'loss|evidence'):
            self.load()

    def test_selected_training_loss_is_also_required_and_explicitly_sha_bound(self):
        loss = str(Path(self.data['training_record']).parent / 'loss.jsonl')
        self.data['evidence_files'].pop(loss)
        self.save()
        with self.assertRaisesRegex(ValueError, 'loss|evidence'):
            self.load()
        (self.root / loss).unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.load()

    def test_missing_and_mutated_ancestor_loss_are_rejected(self):
        entry = self.data['lineage'][0]
        loss = self.root / Path(entry['training_record']).parent / 'loss.jsonl'
        loss.write_text('changed loss bytes')
        with self.assertRaisesRegex(ValueError, 'hash|evidence'):
            self.load()
        loss.unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()

    def test_verification_and_bundle_bind_all_ancestor_weights_records_and_losses(self):
        release = self.valid_load()
        generate_fixture(release)
        report = verify_release(release)
        self.assertEqual(len(report['sources'].get('lineage', [])), 4)
        figure_release(release, panel_size=128)
        staged = stage_release(release)
        bundle_evidence_fixture(release, staged)
        from pokemon_mosaic.release import V3_BUNDLE_SOURCES
        for relative in V3_BUNDLE_SOURCES:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('v3 source fixture\n')
        for relative in ['scripts/pilot_contextual.py', 'scripts/assess_contextual_panels.py', 'scripts/monitor_gpu.py']:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('contextual evidence reproduction fixture\n')
        observations=[]
        for filename in ['gpu-monitor.jsonl','gpu-summary.json','visual-review.json','performance.json']:
            path=release.path('report_root')/filename
            path.write_text('{"observation":"completed after recipe freeze"}\n')
            observations.append(path.relative_to(self.root).as_posix())
        output = self.root / 'deliverables/lineage.zip'
        bundle_release(release, output=output)
        with zipfile.ZipFile(output) as archive:
            manifest = json.loads(archive.read('BUNDLE_MANIFEST.json'))
            for relative in observations:
                self.assertEqual(archive.read(relative),(self.root/relative).read_bytes())
                self.assertEqual(manifest['files'][relative]['sha256'],file_sha256(self.root/relative))
            for entry in self.data['lineage']:
                loss = str(Path(entry['training_record']).parent / 'loss.jsonl')
                for relative in [entry['adapter'], entry['training_record'], loss]:
                    self.assertIn(relative, archive.namelist())
                    self.assertEqual(manifest['files'][relative]['sha256'], file_sha256(self.root / relative))
            for relative in V3_BUNDLE_SOURCES:
                self.assertIn(relative, archive.namelist())
            self.assertIn('scripts/pilot_contextual.py', archive.namelist())
            self.assertIn('scripts/assess_contextual_panels.py', archive.namelist())
            self.assertIn('scripts/monitor_gpu.py', archive.namelist())
            extracted = self.root / 'extracted'
            archive.extractall(extracted)
        restored = load_release(extracted / self.recipe.relative_to(self.root), root=extracted)
        self.assertEqual(restored.sha256, release.sha256)
        self.assertEqual(len(restored.data['lineage']), 4)
        entry = self.data['lineage'][0]
        (self.root / entry['adapter']).write_bytes(b'changed validated ancestor')
        with self.assertRaisesRegex(ValueError, 'hash'):
            validate_verification(release)

    def test_extracted_legacy_bundle_generates_and_stages_without_contextual_module(self):
        legacy = self.root / 'legacy'
        legacy.mkdir()
        recipe = fixture(legacy)
        release = load_release(recipe, root=legacy)
        generate_fixture(release)
        verify_release(release)
        figure_release(release, panel_size=128)
        staged = stage_release(release)
        bundle_evidence_fixture(release, staged)
        repository = Path(__file__).resolve().parents[1]
        # Use actual code in a fresh interpreter: in-process fixture imports
        # would silently obtain missing v3 modules from the host repository.
        for relative in BUNDLE_SOURCES:
            if relative.endswith('.py'):
                (legacy / relative).write_bytes((repository / relative).read_bytes())
        output = legacy / 'deliverables/legacy.zip'
        bundle_release(release, output=output)
        extracted = legacy / 'extracted'
        with zipfile.ZipFile(output) as archive:
            self.assertNotIn('pokemon_mosaic/contextual.py', archive.namelist())
            self.assertNotIn('recipes/checkpoint-panel-v3.json', archive.namelist())
            archive.extractall(extracted)
        script = '''
from pokemon_mosaic.release import load_release, verify_release, stage_release
from pokemon_mosaic.generate import generate_mosaic
from tests.test_generation import FakeBackend
release=load_release('recipes/gallery-v2.json')
for species,method in release.pairs():
    generate_mosaic(release.config(method),species,release.catalog,release.path('adapter'),
        release.run_path(species,method),backend=FakeBackend(),
        prompt_plan=release.data['prompts'][species],release_sha256=release.sha256)
assert verify_release(release)['total_tiles']==16
assert len(stage_release(release)['gallery'])==2
print('EXTRACTED_LEGACY_GENERATION_PASSED')
'''
        environment = dict(os.environ, PYTHONPATH=str(extracted))
        result = subprocess.run([sys.executable, '-c', script], cwd=extracted, env=environment,
                                text=True, capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('EXTRACTED_LEGACY_GENERATION_PASSED', result.stdout)


if __name__ == '__main__':
    unittest.main()
