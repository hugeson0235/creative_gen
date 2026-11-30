import copy
import tempfile
import unittest
from pathlib import Path

from scripts.check_photoquilt_gen1 import evidence_directory, verify_gallery_report, verify_repeat_report


HASH = '0' * 64


def repeat_fixture(line, *, canonical=None):
    species = list(reversed(line))
    family = species[0]
    cells = [[depth, depth + 3] for depth in range(len(line))]
    entry = {'species': family, 'method': 'photoquilt', 'manifest_sha256': HASH}
    bindings = {name: {'root_species': family, 'node_id': f'root-{depth}'}
                for depth, name in enumerate(species[1:], start=1)}
    if canonical:
        bindings[species[-1]] = {'root_species': canonical, 'node_id': 'root-canonical'}
    expected = {'entry': entry, 'line': line, 'cells': cells, 'bindings': bindings, 'method_tabs': ['photoquilt']}

    def move(start, stop, control):
        cell = cells[min(start, stop) % len(cells)]
        return {'from_depth': start, 'to_depth': stop, 'control': control,
                'zoom_steps': 1, 'source_cell': cell,
                'from_species': species[start % len(species)], 'to_species': species[stop % len(species)],
                'max_alignment_delta_css_px': 0.0001}

    top = 2 * len(line)
    depths = [*range(top + 1), *range(top - 1, -1, -1)]
    moves = [move(first, second, 'button' if min(first, second) == top - 2 else 'wheel')
             for first, second in zip(depths, depths[1:])]
    base, parent = len(line) - 1, len(line) - 2
    roundtrip = [move(base, parent, 'wheel'), move(parent, base, 'wheel')]
    direct = species[1:-1] if canonical else species[1:]
    shared = [{'species': species[-1], **bindings[species[-1]]}] if canonical else []
    report = {
        'family': family, 'catalog_sha256': HASH, 'manifest_sha256': HASH,
        'page_errors': [], 'synthetic_fixture': False, 'default_method': 'photoquilt',
        'species': species, 'method_tabs': ['photoquilt'],
        'direct_earlier_records': direct, 'shared_earlier_records': shared,
        'base_route': 'branch' if canonical else 'direct', 'base_roundtrip': roundtrip,
        'direct_base_roundtrip': [] if canonical else roundtrip, 'moves': moves,
    }
    return expected, report


class Gen1BrowserReceiptTests(unittest.TestCase):
    def test_accepts_branch_and_direct_routes_with_exact_transition_counts(self):
        for line, canonical, count in ((['eevee', 'jolteon'], 'vaporeon', 8),
                                       (['eevee', 'vaporeon'], None, 8),
                                       (['bulbasaur', 'ivysaur', 'venusaur'], None, 12)):
            with self.subTest(line=line):
                expected, report = repeat_fixture(line, canonical=canonical)
                result = verify_repeat_report(report, expected, HASH)
                self.assertEqual(result['cycle_transitions'], count)
                self.assertEqual(result['base_route'], 'branch' if canonical else 'direct')

    def test_rejects_wrong_branch_repeat_cell_and_browser_hashes(self):
        expected, report = repeat_fixture(['eevee', 'jolteon'], canonical='vaporeon')
        for key, value in [('manifest_sha256', '1' * 64), ('base_route', 'direct'), ('synthetic_fixture', True),
                           ('shared_earlier_records', [{'species': 'eevee', 'root_species': 'flareon'}])]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'jolteon'):
                verify_repeat_report({**report, key: value}, expected, HASH)
        invalid = copy.deepcopy(report)
        invalid['moves'][1]['source_cell'] = [1, 1]
        with self.assertRaisesRegex(ValueError, 'jolteon'):
            verify_repeat_report(invalid, expected, HASH)
        invalid = copy.deepcopy(report)
        invalid['base_roundtrip'][1]['zoom_steps'] = 2
        with self.assertRaisesRegex(ValueError, 'jolteon'):
            verify_repeat_report(invalid, expected, HASH)

    def test_gallery_checks_desktop_mobile_hashes_and_exact_index_state(self):
        expected_index = {'indexed': 151, 'active': 126, 'inactive': 25}
        expected_manifests = {'jolteon/photoquilt': HASH}
        pair = {'species': 'jolteon', 'method': 'photoquilt'}
        report = {
            'served_catalog': {'sha256': HASH}, 'page_errors': [], 'kanto_index': expected_index,
            'tested_pairs': [pair], 'tested_mobile_pairs': [pair],
            'served_manifests': {'jolteon/photoquilt': {'sha256': HASH}},
        }
        verify_gallery_report(report, HASH, expected_index, expected_manifests)
        for key, value in [('kanto_index', {**expected_index, 'active': 125}), ('tested_mobile_pairs', [pair, pair]),
                           ('served_manifests', {'jolteon/photoquilt': {'sha256': '1' * 64}})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_gallery_report({**report, key: value}, HASH, expected_index, expected_manifests)

    def test_evidence_attempts_leave_prior_reports_intact(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'evidence'
            first = evidence_directory(output)
            first.joinpath('report.json').write_text('first run')
            second = evidence_directory(output)
            third = evidence_directory(output)
            self.assertEqual(first, output)
            self.assertEqual(second.parent, output)
            self.assertNotEqual(second, third)
            self.assertEqual(output.joinpath('report.json').read_text(), 'first run')


if __name__ == '__main__':
    unittest.main()
