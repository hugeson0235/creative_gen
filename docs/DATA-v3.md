# Contextual Pokémon training data, v3

This iteration replaces solid-color training backgrounds with six real photographic environments. It expands the gallery to twelve complete three-stage evolution lines: the six existing lines plus Caterpie → Metapod → Butterfree, Weedle → Kakuna → Beedrill, Pidgey → Pidgeotto → Pidgeot, Oddish → Gloom → Vileplume, Bellsprout → Weepinbell → Victreebel, and Poliwag → Poliwhirl → Poliwrath.

The character sources remain official artwork PNGs, Dream World SVGs and HOME PNGs from PokeAPI/sprites revision `c0542f7c51215d9672439012838c99f520596cbd`. The dataset contains 36 species and 108 original depiction assets. Each depiction receives every environment at both 45% and 60% of the 512px canvas's longest dimension: 36 composites per species, 216 per environment, and 1,296 composites in total. Trainer flips are augmentation and are not counted as additional original examples. Three styles do not establish three independent camera angles.

Every source retains its original downloaded bytes and SHA-256. SVG rasterization uses CairoSVG 2.8.2 with a 1024px longest viewBox dimension and preserves aspect ratio. Preparation crops only fully transparent margins, geometrically resizes the complete foreground and varies its position slightly. Foreground pixels are not tinted or recolored; fully opaque pixels after resampling retain their RGB values during compositing. A blurred geometric contact shadow lies underneath the subject. It approximates contact rather than performing physically accurate relighting.

Each composite has a same-size, single-channel `L` PNG mask containing the transformed native alpha, with its own SHA-256. The mask excludes the added contact shadow. This supports the explicitly configured foreground-weighted denoising loss. All masks, RGB images, source bytes, dimensions and balanced counts can be validated without a GPU.

## Photograph sources

The exact original-image URLs, byte hashes, Commons SHA-1 values, pinned page revision URLs, author names, license URLs and captured Commons metadata are recorded in [background-sources-v3.json](../recipes/background-sources-v3.json). The recipe embeds the recorded metadata so regeneration does not depend on mutable current API responses. Original photographs and corresponding metadata snapshots are retained under `data/pokemon-v3/source/backgrounds/`.

| Scene | Photograph and author | Image license |
| --- | --- | --- |
| Forest | [Landscape of a wild forest — SpessiG](https://commons.wikimedia.org/wiki/File:Landscape_of_a_wild_forest.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Lake | [Gfp-yellowstone-lake-shoreline — Yinan Chen](https://commons.wikimedia.org/wiki/File:Gfp-yellowstone-lake-shoreline.jpg) | [Explicit author public-domain dedication](https://web.archive.org/web/20230926203737/https://creativecommons.org/licenses/publicdomain/) |
| Meadow | [Emerald Meadow Views — Kullatan Kin](https://commons.wikimedia.org/wiki/File:Emerald_Meadow_Views.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Coast | [Coast at Bicheno Tasmania 20190725-023 — Gary Houston](https://commons.wikimedia.org/wiki/File:Coast_at_Bicheno_Tasmania_20190725-023.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Desert | [Arizona desert 1995 — Ron Clausen](https://commons.wikimedia.org/wiki/File:Arizona_desert_1995.jpg) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Ruins | [Ruins in Delos — Dinkum](https://commons.wikimedia.org/wiki/File:Ruins_in_Delos.JPG) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

The five CC0 records use the uploaders' own-work declarations and image-specific license sections. The lake record uses its explicit author dedication. The general Commons footer is not the image license. Source photographs were visually inspected before preparation. An initially downloaded alpine image was rejected for its conspicuously stylized appearance and is not in the training dataset. Individual upstream editing histories have not been independently audited.

Captions identify the species, diagnostic features and visible scene concisely. The pinned SD2 tokenizer has a 77-token limit; all 216 distinct species/scene caption combinations fit, with a measured maximum of 52 tokens including special tokens. The two geometric sizes share their caption. Each deterministic crop, foreground size/offset and shadow configuration is recorded in metadata. The crop does not guarantee every object described in a wide original photograph remains visible, so descriptions emphasize the principal shared setting.

## Rights and scope

The PokeAPI repository declares CC0, and its license file separately states that the image contents are copyright The Pokémon Company. These are separate facts; underlying Pokémon artwork rights have not been independently cleared. The new photograph licenses do not relicense the Pokémon artwork.

These composites are training augmentation of existing character artwork. They are not additional independent Pokémon depictions or photographs of real creatures. No external image-generation model, learned matting model, learned relighting model or generated training image was added. All original images, masks and photographs are used only for training; target images and mosaic subimages are sampled from the diffusion model at inference.

## Reproduction

```bash
.venv/bin/python -m pokemon_mosaic.data_v3 \
  --output data/pokemon-v3 --catalog data/catalog.json \
  --background-sources recipes/background-sources-v3.json \
  --reuse data/pokemon-v2 \
  --contact-sheet runs/data-v3/contact-sheet.jpg
.venv/bin/python -m pokemon_mosaic.data_v3 --output data/pokemon-v3 --verify-only
```

Existing v2 original bytes can be reused when their recorded pinned source URL and byte hash agree. Missing depictions are downloaded from the same pinned PokeAPI revision. The six photographs are downloaded from their recorded original URLs and must match the recipe's SHA-256. A changed download is rejected rather than silently accepted.

The contact sheet shows all 108 depiction assets in rotating scenes and sizes. A second sheet, `runs/data-v3/scene-variants.jpg`, shows the same Charmeleon depiction across every environment and both scales. Composites still have imperfect grounding and illustration/photo lighting differences; the dataset is intended to teach visible environmental structure while preserving species colors, not to claim physically realistic integration.

## Prepared artifact record

Preparation and full file validation completed successfully for all 1,296 composites and 1,296 masks. All 108 original depiction files have distinct byte hashes. The actual manifests are:

- `data/pokemon-v3/metadata.jsonl`: SHA-256 `0242cbb55c73f054737390a42b9d01f47d87cd4c2f1f806b50c12e4a207fd67c`
- `data/pokemon-v3/provenance.json`: SHA-256 `648e10a09071dc7114d1bb6d15d1381f2d1883ee541e7f2e8d2620b50b7447d1`
- `recipes/background-sources-v3.json`: SHA-256 `7f7a3d9508b075aa0deeb53ec8b758466092860a1a1077c5d51aafa2b0cdc15c`

The validation summary and tokenizer audit are retained at `runs/data-v3/validation.json` and `runs/data-v3/tokenizer-audit.json`. The six new contextual-data tests and five legacy-v2 data tests passed together.
