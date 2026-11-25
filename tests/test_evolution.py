import unittest

from pokemon_mosaic.evolution import build_catalog, predecessor_path


def branch(name, *children):
    return {"species": {"name": name}, "evolves_to": list(children)}


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.catalog = {"species": [
            {"name": "eevee", "predecessor": None},
            {"name": "vaporeon", "predecessor": "eevee"},
            {"name": "flareon", "predecessor": "eevee"},
            {"name": "charmander", "predecessor": None},
            {"name": "charmeleon", "predecessor": "charmander"},
            {"name": "charizard", "predecessor": "charmeleon"},
        ]}

    def test_reverse_ancestry_includes_target_and_stops_at_base(self):
        self.assertEqual(predecessor_path(self.catalog, "charizard"), ["charizard", "charmeleon", "charmander"])
        self.assertEqual(predecessor_path(self.catalog, "charmander"), ["charmander"])

    def test_sibling_branch_never_appears_in_ancestry(self):
        self.assertEqual(predecessor_path(self.catalog, "vaporeon"), ["vaporeon", "eevee"])
        self.assertEqual(predecessor_path(self.catalog, "flareon"), ["flareon", "eevee"])

    def test_unknown_missing_parent_and_cycles_are_rejected(self):
        with self.assertRaises(ValueError):
            predecessor_path(self.catalog, "unknown")
        with self.assertRaises(ValueError):
            predecessor_path({"species": [{"name": "pikachu", "predecessor": "pichu"}]}, "pikachu")
        with self.assertRaises(ValueError):
            predecessor_path({"species": [{"name": "a", "predecessor": "b"}, {"name": "b", "predecessor": "a"}]}, "a")

    def test_pokeapi_tree_builds_distinct_branches_and_english_names(self):
        species = [
            {"id": 133, "name": "eevee", "names": [{"language": {"name": "en"}, "name": "Eevee"}]},
            {"id": 134, "name": "vaporeon", "names": [{"language": {"name": "en"}, "name": "Vaporeon"}]},
            {"id": 136, "name": "flareon", "names": []},
        ]
        tree = {"chain": branch("eevee", branch("vaporeon"), branch("flareon"))}
        catalog = build_catalog(species, [tree], {"eevee": ["normal"], "vaporeon": ["water"], "flareon": ["fire"]})
        by_name = {row["name"]: row for row in catalog["species"]}
        self.assertEqual(by_name["vaporeon"]["evolution_chain"], ["eevee", "vaporeon"])
        self.assertEqual(by_name["flareon"]["predecessor"], "eevee")
        self.assertEqual(by_name["vaporeon"]["types"], ["water"])
        self.assertEqual(by_name["eevee"]["display_name"], "Eevee")
        self.assertEqual(catalog["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
