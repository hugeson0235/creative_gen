"""Release-driven browser QA planning without launching a browser."""
import unittest
import json
import hashlib

from scripts.browser_check import expected_pairs, gallery_entries, unavailable_species, recursive_exemplar, read_served_document


class BrowserReleaseTests(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            'species': [{'name': name} for name in ['charizard', 'gengar', 'eevee']],
            'gallery': [
                {'species': name, 'method': method, 'manifest': f'{name}/{method}/manifest.json'}
                for name in ['charizard', 'gengar'] for method in ['bootstrap', 'guided']
            ],
        }

    def test_profile_cross_product_is_not_limited_to_starters(self):
        self.assertEqual(expected_pairs({'species': ['gengar', 'dragonite'], 'methods': ['bootstrap', 'guided'], 'release_id': 'v2'}),
                         [('gengar', 'bootstrap'), ('gengar', 'guided'), ('dragonite', 'bootstrap'), ('dragonite', 'guided')])

    def test_empty_duplicate_or_unsupported_profile_values_are_rejected(self):
        for profile in [
            {'species': [], 'methods': ['guided']},
            {'species': ['gengar', 'gengar'], 'methods': ['guided']},
            {'species': ['gengar'], 'methods': ['guided', 'guided']},
            {'species': ['gengar'], 'methods': ['unknown']},
        ]:
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                expected_pairs(profile)

    def test_expected_coverage_is_required_and_additional_entries_are_exercised(self):
        self.assertEqual(gallery_entries(self.catalog, [('gengar', 'guided')]), self.catalog['gallery'])
        with self.assertRaisesRegex(ValueError, 'Missing expected'):
            gallery_entries(self.catalog, [('dragonite', 'guided')])

    def test_comparison_method_can_cover_a_subset_of_the_release(self):
        photoquilt = {'species': 'charizard', 'method': 'photoquilt', 'manifest': 'charizard/photoquilt/manifest.json'}
        self.catalog['gallery'].append(photoquilt)
        release = {'species': ['charizard', 'gengar'], 'methods': ['bootstrap', 'guided']}
        self.assertIn(photoquilt, gallery_entries(self.catalog, expected_pairs(release)))

    def test_duplicate_gallery_pairs_and_unknown_species_are_rejected(self):
        self.catalog['gallery'].append(dict(self.catalog['gallery'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            gallery_entries(self.catalog)
        self.catalog['gallery'] = [{'species': 'missing', 'method': 'guided', 'manifest': 'x.json'}]
        with self.assertRaisesRegex(ValueError, 'catalog species'):
            gallery_entries(self.catalog)

    def test_legacy_six_count_remains_strict(self):
        with self.assertRaisesRegex(ValueError, 'six'):
            gallery_entries(self.catalog, require_six=True)

    def test_six_root_release_covers_all_twelve_pairs(self):
        roots = ['charizard', 'venusaur', 'blastoise', 'alakazam', 'gengar', 'dragonite']
        pairs = expected_pairs({'species': roots, 'methods': ['bootstrap', 'guided']})
        catalog = {'species': [{'name': name} for name in roots], 'gallery': [
            {'species': name, 'method': method, 'manifest': f'{name}/{method}.json'} for name, method in pairs]}
        self.assertEqual(len(gallery_entries(catalog, pairs)), 12)
        with self.assertRaisesRegex(ValueError, 'six'):
            gallery_entries(catalog, pairs, require_six=True)
        catalog['gallery'] = catalog['gallery'][:6]
        self.assertEqual(len(gallery_entries(catalog, require_six=True)), 6)

    def test_unavailable_species_is_chosen_from_actual_catalog(self):
        self.assertEqual(unavailable_species(self.catalog)['name'], 'eevee')
        self.catalog['generated_views'] = {
            'eevee': {'guided': {'root_species': 'charizard', 'node_id': 'child'}}
        }
        self.assertIsNone(unavailable_species(self.catalog))

    def test_recursive_exemplar_prefers_charizard_but_supports_other_species(self):
        gengar = self.catalog['gallery'][2]
        charizard = self.catalog['gallery'][0]
        self.assertIs(recursive_exemplar([gengar, charizard]), charizard)
        self.assertIs(recursive_exemplar([gengar]), gengar)
        self.assertIsNone(recursive_exemplar([]))

    def test_expected_release_is_checked_against_actual_served_bytes(self):
        raw=json.dumps({'release_sha256':'actual','run_hash':'run'}).encode()
        with self.assertRaisesRegex(ValueError,'served.*release'):
            read_served_document(raw,'expected')
        payload,digest=read_served_document(raw,'actual')
        self.assertEqual(payload['run_hash'],'run')
        self.assertEqual(digest,hashlib.sha256(raw).hexdigest())
        self.assertEqual(read_served_document(b'{}',None)[0],{})


if __name__ == '__main__':
    unittest.main()
