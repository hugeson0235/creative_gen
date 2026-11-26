"""Bounded real-AVIF checks for the create-only display exporter."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

try:
    from pokemon_mosaic.web_export import export_avif
except ImportError:
    export_avif = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class WebExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = Image.new('RGB', (512, 512), '#18315f')
        draw = ImageDraw.Draw(image)
        for index in range(24):
            draw.rectangle((index * 21, 0, index * 21 + 12, 511), fill=(index * 9, 230 - index * 7, 30 + index * 8))
            draw.ellipse((index * 11, index * 8, index * 11 + 70, index * 8 + 90), outline='white', width=3)
        native, preview = io.BytesIO(), io.BytesIO()
        image.save(native, format='PNG')
        image.resize((2048, 2048), Image.Resampling.LANCZOS).save(preview, format='WEBP', quality=92)
        cls.native_bytes, cls.preview_bytes = native.getvalue(), preview.getvalue()

    def setUp(self):
        self.assertTrue(callable(export_avif), 'Native AVIF export API is not implemented')
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.catalog = {'schema_version': 1, 'release_sha256': 'a' * 64,
                        'species': [{'name': 'charizard'}], 'gallery': [], 'source': {'images_downloaded': False}}
        self.runs = []
        for method in ['bootstrap', 'guided']:
            run = self.root / 'sources' / 'charizard' / method
            nodes = {}
            for node_id, grid, parent, parent_tile in [('root', 2, None, None), ('root-0-1', 1, 'root', [0, 1])]:
                directory = run / 'nodes' / node_id
                (directory / 'tiles').mkdir(parents=True)
                (directory / 'preview.webp').write_bytes(self.preview_bytes)
                (directory / 'target.png').write_bytes(self.native_bytes)
                (directory / 'mosaic.png').write_bytes(self.native_bytes)
                (directory / 'anchor.pt').write_bytes(b'private-anchor')
                tiles = []
                for row in range(grid):
                    for col in range(grid):
                        path = directory / 'tiles' / f'{row}_{col}.png'
                        path.write_bytes(self.native_bytes)
                        latent = path.with_suffix('.pt')
                        latent.write_bytes(b'private-latent')
                        tiles.append({'row': row, 'col': col, 'image': path.relative_to(run).as_posix(),
                                      'image_sha256': digest(path), 'child_id': 'root-0-1' if node_id == 'root' and (row, col) == (0, 1) else None,
                                      'latent': latent.relative_to(run).as_posix(), 'latent_sha256': digest(latent),
                                      'seed': 19 + row * grid + col, 'identity': {'prompt': 'private full generation prompt'},
                                      'guidance_target_sha256': 'd' * 64})
                nodes[node_id] = {'id': node_id, 'species': 'charizard', 'tile_species': 'charmander',
                                  'parent_id': parent, 'parent_tile': parent_tile, 'grid': grid, 'width': grid * 512, 'height': grid * 512,
                                  'anchor': f'nodes/{node_id}/anchor.pt', 'anchor_sha256': digest(directory / 'anchor.pt'),
                                  'selected_tiles': [[0, 1]] if node_id == 'root' else [], 'tiles': tiles,
                                  'preview': f'nodes/{node_id}/preview.webp', 'target': f'nodes/{node_id}/target.png',
                                  'mosaic': f'nodes/{node_id}/mosaic.png', 'pyramid': {'levels': []},
                                  'asset_sha256': {name: digest(directory / name) for name in ['preview.webp', 'target.png', 'mosaic.png']}}
            manifest = {'schema_version': 1, 'complete': True, 'root_id': 'root', 'species': 'charizard', 'method': method,
                        'release_sha256': 'a' * 64, 'run_hash': ('b' if method == 'bootstrap' else 'c') * 64,
                        'config': {'tile_size': 512, 'foreground_protection': 0.9}, 'metrics': {'sampled_tiles': 5},
                        'target_recipe': {'prompt': 'full source target recipe'}, 'nodes': nodes}
            (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            self.runs.append(run)
        self.output = self.root / 'candidate'
        self.report = self.root / 'provenance.json'

    def mutate(self, update, index=0):
        path = self.runs[index] / 'manifest.json'
        value = json.loads(path.read_text())
        update(value)
        path.write_text(json.dumps(value))

    def invoke(self, **kwargs):
        return export_avif(self.catalog, self.runs, self.output, report_path=self.report, **kwargs)

    def test_exports_bound_native_avif_and_minified_public_fields_without_mutating_inputs(self):
        before = {path: digest(path) for run in self.runs for path in run.rglob('*') if path.is_file()}
        original_catalog = copy.deepcopy(self.catalog)
        result = self.invoke()
        report = json.loads(self.report.read_text())
        self.assertTrue(report['complete'])
        self.assertEqual(result, report)
        self.assertEqual(report['coverage'], {'runs': 2, 'nodes': 4, 'native_tiles': 10, 'previews': 4, 'targets': 4, 'files': 22})
        self.assertEqual(len(list(self.output.rglob('*.avif'))), 18)
        self.assertFalse(list(self.output.rglob('*.pt')))
        self.assertFalse(list(self.output.rglob('*.png')))
        self.assertFalse(list(self.output.rglob('*.webp')))
        self.assertEqual(self.catalog, original_catalog)
        self.assertEqual(before, {path: digest(path) for path in before})
        self.assertEqual(report['payload_bytes_with_shell_reserve'], report['data_bytes'] + 2**20)
        self.assertEqual((self.output / '.generated-gallery').read_text(), 'Generated by pokemon_mosaic.gallery; contains no training images or model weights.\n')
        catalog = json.loads((self.output / 'catalog.json').read_text())
        self.assertEqual(catalog['release_sha256'], 'a' * 64)
        self.assertEqual([(e['species'], e['method']) for e in catalog['gallery']], [('charizard', 'bootstrap'), ('charizard', 'guided')])
        for run in self.runs:
            original = json.loads((run / 'manifest.json').read_text())
            public_path = self.output / 'gallery' / 'charizard' / original['method'] / 'manifest.json'
            raw = public_path.read_bytes()
            self.assertEqual(raw, json.dumps(json.loads(raw), ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode())
            public = json.loads(raw)
            self.assertEqual(public['source_manifest_sha256'], digest(run / 'manifest.json'))
            self.assertEqual(public['config'], original['config'])
            self.assertEqual(public['metrics'], original['metrics'])
            for node_id, node in public['nodes'].items():
                self.assertNotIn('anchor', node)
                self.assertIsNone(node['pyramid'])
                self.assertEqual(node['mosaic'], node['preview'])
                self.assertEqual(node['source_asset_sha256'], original['nodes'][node_id]['asset_sha256'])
                for tile in node['tiles']:
                    self.assertEqual(set(tile), {'row', 'col', 'image', 'child_id', 'source_image_sha256', 'image_sha256'})
                    source = next(t for t in original['nodes'][node_id]['tiles'] if (t['row'], t['col']) == (tile['row'], tile['col']))
                    self.assertEqual(tile['source_image_sha256'], source['image_sha256'])
                    target = public_path.parent / tile['image']
                    self.assertEqual(tile['image_sha256'], digest(target))
                    with Image.open(target) as decoded:
                        decoded.load()
                        self.assertEqual(decoded.size, (512, 512))
        for entry in report['files']:
            path = self.output / entry['path']
            self.assertEqual(entry['sha256'], digest(path))
            self.assertEqual(entry['bytes'], path.stat().st_size)
            if entry['kind'] in ['tile', 'target', 'preview']:
                self.assertEqual(entry['source_sha256'], digest(entry['source_path']))
                with Image.open(path) as decoded:
                    self.assertEqual(list(decoded.size), entry['dimensions'])
                self.assertEqual(entry['quality'], {'tile': 30, 'preview': 50, 'target': 60}[entry['kind']])
        self.assertEqual(report['helper']['sha256'], hashlib.sha256(report['helper']['source_utf8'].encode()).hexdigest())

    def test_q25_is_an_explicit_api_fallback(self):
        report = self.invoke(native_quality=25)
        self.assertEqual({r['quality'] for r in report['files'] if r['kind'] == 'tile'}, {25})

    def test_rejects_corrupt_tile_bytes(self):
        with (self.runs[0] / 'nodes/root/tiles/0_0.png').open('ab') as stream:
            stream.write(b'corrupt-after-recording')
        with self.assertRaisesRegex(ValueError, 'SHA|hash'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_native_dimensions_even_with_matching_hash(self):
        path = self.runs[0] / 'nodes/root/tiles/0_0.png'
        Image.new('RGB', (256, 512), 'red').save(path)
        self.mutate(lambda m: m['nodes']['root']['tiles'][0].update(image_sha256=digest(path)))
        with self.assertRaisesRegex(ValueError, 'dimension|512'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_preview_dimensions_even_with_matching_hash(self):
        path = self.runs[0] / 'nodes/root/preview.webp'
        Image.new('RGB', (1024, 1024), 'red').save(path)
        self.mutate(lambda m: m['nodes']['root']['asset_sha256'].update({'preview.webp': digest(path)}))
        with self.assertRaisesRegex(ValueError, 'dimension|2048'):
            self.invoke()

    def test_rejects_renamed_jpeg_despite_png_extension_and_matching_hash(self):
        path = self.runs[0] / 'nodes/root/tiles/0_0.png'
        Image.new('RGB', (512, 512), 'red').save(path, format='JPEG')
        self.mutate(lambda m: m['nodes']['root']['tiles'][0].update(image_sha256=digest(path)))
        with self.assertRaisesRegex(ValueError, 'format|PNG'):
            self.invoke()

    def test_empty_directory_created_during_encoding_is_never_overwritten(self):
        import pokemon_mosaic.web_export as module
        publish = module._publish_directory
        occupied_inode = []
        def concurrent_directory(source, destination):
            destination.mkdir()
            occupied_inode.append(destination.stat().st_ino)
            publish(source, destination)
        with patch.object(module, '_publish_directory', side_effect=concurrent_directory):
            with self.assertRaisesRegex(ValueError, 'exist|File exists'):
                self.invoke()
        self.assertEqual(self.output.stat().st_ino, occupied_inode[0])
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertFalse(self.report.exists())

    def test_rejects_source_path_escape(self):
        self.mutate(lambda m: m['nodes']['root']['tiles'][0].update(image='../private.png'))
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_rejects_symlink_source(self):
        source = self.runs[0] / 'nodes/root/tiles/0_0.png'
        external = self.root / 'external.png'
        source.rename(external)
        source.symlink_to(external)
        with self.assertRaisesRegex(ValueError, 'symlink|Symlink'):
            self.invoke()

    def test_rejects_duplicate_pair(self):
        self.runs.append(self.runs[0])
        with self.assertRaisesRegex(ValueError, 'Duplicate|duplicate'):
            self.invoke()

    def test_rejects_missing_method_pair(self):
        self.runs.pop()
        with self.assertRaisesRegex(ValueError, 'pair|method|coverage'):
            self.invoke()

    def test_rejects_duplicate_coordinate(self):
        self.mutate(lambda m: m['nodes']['root']['tiles'][1].update(row=0, col=0))
        with self.assertRaisesRegex(ValueError, 'coordinate|Duplicate|duplicate'):
            self.invoke()

    def test_rejects_incomplete_coordinate_coverage(self):
        self.mutate(lambda m: m['nodes']['root']['tiles'].pop())
        with self.assertRaisesRegex(ValueError, 'coordinate|coverage|count'):
            self.invoke()

    def test_rejects_missing_child(self):
        self.mutate(lambda m: m['nodes']['root']['tiles'][1].update(child_id='missing'))
        with self.assertRaisesRegex(ValueError, 'child|node'):
            self.invoke()

    def test_rejects_release_mismatch(self):
        self.mutate(lambda m: m.update(release_sha256='e' * 64))
        with self.assertRaisesRegex(ValueError, 'release|Release'):
            self.invoke()

    def test_refuses_even_empty_occupied_output(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'exist|occupied'):
            self.invoke()
        self.assertTrue(self.output.is_dir())
        self.assertEqual(list(self.output.iterdir()), [])

    def test_refuses_existing_report_without_changing_it(self):
        self.report.write_text('previous report')
        with self.assertRaisesRegex(ValueError, 'exist|occupied'):
            self.invoke()
        self.assertEqual(self.report.read_text(), 'previous report')
        self.assertFalse(self.output.exists())

    def test_report_race_keeps_existing_report_and_records_published_candidate(self):
        import pokemon_mosaic.web_export as module
        publish = module._publish_report
        def concurrent_report(path, raw):
            path.write_text('concurrent existing report')
            publish(path, raw)
        with patch.object(module, '_publish_report', side_effect=concurrent_report):
            with self.assertRaises(ValueError) as caught:
                self.invoke()
        self.assertEqual(self.report.read_text(), 'concurrent existing report')
        self.assertTrue(self.output.is_dir())
        self.assertTrue(hasattr(caught.exception, 'diagnostic_path'), 'Published candidate failure needs owned diagnostics')
        diagnostic = Path(caught.exception.diagnostic_path)
        self.assertTrue(diagnostic.is_file())
        evidence = json.loads(diagnostic.read_text())
        self.assertFalse(evidence['complete'])
        self.assertEqual(evidence['published_candidate_path'], str(self.output))

    def test_rejects_output_input_overlap(self):
        self.output = self.runs[0] / 'candidate'
        with self.assertRaisesRegex(ValueError, 'overlap|input|source'):
            self.invoke()

    def test_rejects_report_inside_candidate(self):
        self.report = self.output / 'report.json'
        with self.assertRaisesRegex(ValueError, 'outside|overlap'):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_budget_failure_keeps_owned_diagnostics_and_no_published_candidate(self):
        before = digest(self.runs[0] / 'manifest.json')
        with self.assertRaisesRegex(ValueError, 'budget|payload') as caught:
            self.invoke(max_payload_bytes=2**20 + 1)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(digest(self.runs[0] / 'manifest.json'), before)
        error = caught.exception
        self.assertTrue(Path(error.temporary_path).is_dir())
        self.assertTrue(Path(error.diagnostic_path).is_file())
        self.assertFalse(json.loads(Path(error.diagnostic_path).read_text())['complete'])

    def test_cli_exposes_recipe_and_explicit_q25_fallback_without_loading_gpu(self):
        command = [sys.executable, '-m', 'pokemon_mosaic.web_export', '--help']
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertIn('--recipe', result.stdout)
        self.assertIn('--fallback-q25', result.stdout)


if __name__ == '__main__':
    unittest.main()
