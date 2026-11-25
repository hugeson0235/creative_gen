import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from pokemon_mosaic.data_v2 import BACKGROUND_KEYS, FAMILIES, FEATURES, fit_rgba, prepare_sources, select_species


CHAINS = [
    [(1, "bulbasaur"), (2, "ivysaur"), (3, "venusaur")],
    [(4, "charmander"), (5, "charmeleon"), (6, "charizard")],
    [(7, "squirtle"), (8, "wartortle"), (9, "blastoise")],
    [(63, "abra"), (64, "kadabra"), (65, "alakazam")],
    [(92, "gastly"), (93, "haunter"), (94, "gengar")],
    [(147, "dratini"), (148, "dragonair"), (149, "dragonite")],
]


def catalog_fixture():
    rows = []
    for chain in CHAINS:
        parent = None
        for number, name in chain:
            rows.append({"id": number, "name": name, "display_name": name.title(), "predecessor": parent})
            parent = name
    return {"species": rows}


def source_fixture():
    result = []
    for index, row in enumerate(catalog_fixture()["species"]):
        for family_index, family in enumerate(FAMILIES):
            color = (40 + index * 7, 50 + family_index * 50, 120, 255)
            if family == "dream-world":
                raw = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
                       f'<rect x="3" y="3" width="10" height="10" fill="rgb{color[:3]}"/></svg>').encode()
            else:
                image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
                image.paste(color, (3, 3, 13, 13))
                stream = io.BytesIO()
                image.save(stream, format="PNG")
                raw = stream.getvalue()
            result.append({"species": row["name"], "id": row["id"], "family": family,
                           "url": f"https://example.test/{family}/{row['id']}", "raw": raw})
    return result


class ExpandedDataTests(unittest.TestCase):
    def test_selection_contains_every_stage_of_exactly_six_roots(self):
        selected = select_species(catalog_fixture())
        self.assertEqual(len(selected), 18)
        self.assertEqual({row["name"] for row in selected}, {name for chain in CHAINS for _, name in chain})
        damaged = catalog_fixture()
        damaged["species"] = [row for row in damaged["species"] if row["name"] != "kadabra"]
        with self.assertRaises(ValueError):
            select_species(damaged)

    def test_fitting_keeps_native_alpha_and_foreground_color_with_margins(self):
        image = Image.new("RGBA", (20, 12), (0, 0, 0, 0))
        image.paste((210, 45, 12, 255), (2, 2, 18, 10))
        fitted = fit_rgba(image, size=100, padding_fraction=.1)
        self.assertEqual(fitted.mode, "RGBA")
        self.assertEqual(fitted.size, (100, 100))
        self.assertEqual(fitted.getpixel((50, 50)), (210, 45, 12, 255))
        self.assertEqual(fitted.getpixel((0, 0))[3], 0)
        x0, y0, x1, y1 = fitted.getbbox()
        self.assertGreaterEqual(x0, 10)
        self.assertLessEqual(x1, 90)
        self.assertGreater(y0, 10)
        self.assertLess(y1, 90)

    def test_full_preparation_has_balanced_backgrounds_captions_and_original_hashes(self):
        sources = source_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            report = prepare_sources(sources, output, catalog_fixture(), license_bytes=b"fixture license", size=32)
            rows = [json.loads(line) for line in (output / "metadata.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 324)
            self.assertEqual(report["source_images"], 54)
            self.assertEqual(set(report["counts"].values()), {18})
            self.assertEqual(set(report["background_counts"].values()), {54})
            expected_hash = hashlib.sha256(sources[0]["raw"]).hexdigest()
            matching = [row for row in rows if row["species"] == sources[0]["species"] and row["source_family"] == sources[0]["family"]]
            self.assertEqual(len(matching), 6)
            self.assertEqual({row["source_sha256"] for row in matching}, {expected_hash})
            self.assertEqual({row["background_key"] for row in matching}, set(BACKGROUND_KEYS))
            for row in matching:
                self.assertIn("Bulbasaur", row["text"])
                self.assertIn(row["background_name"], row["text"])
                self.assertIn(FEATURES["bulbasaur"], row["text"])
                with Image.open(output / row["file_name"]) as image:
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.getpixel((0, 0)), tuple(bytes.fromhex(row["background_hex"].lstrip("#"))))
                self.assertEqual(hashlib.sha256((output / row["file_name"]).read_bytes()).hexdigest(), row["prepared_sha256"])

    def test_identical_sources_produce_identical_manifests_without_counting_flips(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "a", Path(temporary) / "b"
            sources = source_fixture()
            a = prepare_sources(sources, first, catalog_fixture(), license_bytes=b"fixture license", size=32)
            b = prepare_sources(list(reversed(sources)), second, catalog_fixture(), license_bytes=b"fixture license", size=32)
            self.assertEqual((first / "metadata.jsonl").read_bytes(), (second / "metadata.jsonl").read_bytes())
            self.assertEqual(a, b)
            self.assertEqual(a["prepared_variants"], 324)
            self.assertFalse(a["independent_angles_verified"])

    def test_missing_depiction_and_opaque_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "coverage"):
                prepare_sources(source_fixture()[:-1], Path(temporary), catalog_fixture(), license_bytes=b"fixture license", size=32)
        with tempfile.TemporaryDirectory() as temporary:
            sources = source_fixture()
            stream = io.BytesIO()
            Image.new("RGB", (16, 16), "white").save(stream, format="PNG")
            sources[0]["raw"] = stream.getvalue()
            with self.assertRaisesRegex(ValueError, "alpha|transparen"):
                prepare_sources(sources, Path(temporary), catalog_fixture(), license_bytes=b"fixture license", size=32)


if __name__ == "__main__":
    unittest.main()
