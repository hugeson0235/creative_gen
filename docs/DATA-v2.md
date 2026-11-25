# Expanded training data

The v2 preparation produces **54 unique source depictions, 324 background composites, and 18 species**. The trainer caches each composite unflipped and horizontally mirrored, yielding **648 cached variants**. Backgrounds and flips are augmentation, not additional source images or an independent holdout. This document records data preparation; it makes no claim about a completed checkpoint or generated-image quality.

## Pinned sources and coverage

All source images come from [PokeAPI/sprites revision `c0542f7c51215d9672439012838c99f520596cbd`](https://github.com/PokeAPI/sprites/tree/c0542f7c51215d9672439012838c99f520596cbd). Each species supplies one official-artwork PNG, one Dream World SVG, and one HOME PNG. These are three depiction families, not verified independent camera angles. The v1 HF starter official artwork is not added again as a fourth depiction.

| Evolution line | Pokédex IDs |
|---|---|
| Bulbasaur → Ivysaur → Venusaur | 1, 2, 3 |
| Charmander → Charmeleon → Charizard | 4, 5, 6 |
| Squirtle → Wartortle → Blastoise | 7, 8, 9 |
| Abra → Kadabra → Alakazam | 63, 64, 65 |
| Gastly → Haunter → Gengar | 92, 93, 94 |
| Dratini → Dragonair → Dragonite | 147, 148, 149 |

Original download paths use the prefix `https://raw.githubusercontent.com/PokeAPI/sprites/c0542f7c51215d9672439012838c99f520596cbd/` and the following suffixes, substituting the numeric ID:

```text
sprites/pokemon/other/official-artwork/{id}.png
sprites/pokemon/other/dream-world/{id}.svg
sprites/pokemon/other/home/{id}.png
```

Exact URLs and original-byte SHA256 hashes are recorded per asset in the provenance export. `data/catalog.json` supplies image-free PokéAPI names and evolution relationships; preparation rejects missing or unexpected stages in these six lines.

## Alpha, backgrounds and captions

Native PNG transparency is retained. CairoSVG 2.8.2 rasterizes SVGs with their aspect ratio preserved and longest viewBox dimension at 1024 pixels. Preparation crops to the complete nonempty alpha bounds, scales proportionally within an approximately 80% square, and centers the result on a transparent 512×512 canvas. Detached hands, flames, gas, wings and other visible extremities remain within the bounds. Transparent standardized PNGs are saved separately before RGB compositing.

Every depiction receives all six backgrounds, giving 18 composites per species and 54 per background:

| Background | Hex |
|---|---|
| White | `#FFFFFF` |
| Warm ivory | `#F2EBDD` |
| Pale warm gray | `#DDDAD5` |
| Pale sand | `#E5D6C2` |
| Pale lavender | `#E8E2EF` |
| Pale sage | `#E3EBDD` |

There is no foreground hue augmentation or learned matting/segmentation. Captions name the species, depiction style, diagnostic stage features and actual background. Features come from the shared `pokemon_mosaic/prompts.py`; Venusaur specifies a fully open flower and Blastoise two shoulder cannons. Some source views partially occlude anatomy, so captions describe species features rather than asserting that every feature is equally visible in every view. These assets are training inputs only, never inference reference images.

## Reproduction and records

From the repository root, with the project's pinned dependencies installed:

```bash
.venv/bin/python -m pokemon_mosaic.evolution --output data/catalog.json --max-species 151
.venv/bin/python -m pokemon_mosaic.data_v2 --output data/pokemon-v2 --catalog data/catalog.json
.venv/bin/python -m unittest tests.test_data_v2
```

The output contains untouched originals and download records in `source/`, standardized transparent depictions in `alpha/`, composites in `images/`, and `metadata.jsonl` plus `provenance.json`. Metadata binds original, alpha and composite hashes to captions, species, palette and revision. Its SHA256 is `63b5b24a4fc2d56e95bfb6d78c80bf5a9298a4e6c5b8b358ce62bbcf4b7146d9`. The CPU contact sheet is `runs/data-v2/contact-sheet.jpg`.

## Rights and origin

The pinned [upstream license notice](https://github.com/PokeAPI/sprites/blob/c0542f7c51215d9672439012838c99f520596cbd/LICENCE.txt) declares repository CC0 while separately identifying image copyright as belonging to The Pokémon Company. Its original bytes are retained in `source/LICENCE.txt`; underlying artwork rights clearance is unverified. No external generative-model data was added, and individual upstream production histories were not independently audited. Dataset preparation does not certify course clearance.
