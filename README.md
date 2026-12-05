<h1 align="center">Recursive Photomosaic</h1>

<p align="center">KAIST AIC313 CreativeGen Project, Fall 2026 · Team 01</p>

<p align="center">
  <a href="https://pokemon-evolution-atlas.hugeson0235.chatgpt.site/?dex=pokemon"><img src="docs/demo/pokedex-logo.png" width="46%" alt="Open Pokédex"></a>
  &nbsp;
  <a href="https://pokemon-evolution-atlas.hugeson0235.chatgpt.site/?dex=marvel"><img src="docs/demo/marvedex-logo.png" width="46%" alt="Open Marvédex"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/demo/pokedex.webp">
    <img src="docs/demo/pokedex.gif" width="46%" alt="Pokédex zooms out through Bulbasaur, Ivysaur, and Venusaur">
  </picture>
  &nbsp;
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/demo/marvedex.webp">
    <img src="docs/demo/marvedex.gif" width="46%" alt="Marvédex zooms out through all five hero mosaics">
  </picture>
</p>

Zoom into a linked tile to discover another full mosaic inside it.

**Pokédex** covers 126 Generation I Pokémon through recursive 16×16 PhotoQuilt mosaics, with a bonus MissingNo. entry. Explore Charizard from afar, then zoom into a linked Charmeleon tile to see the Charmander images that make it up.

**Marvédex** links five hero mosaics in a loop through Spider-Man, Iron Man, Captain America, Hulk, and Thor.

<p align="center">
  <a href="#controls">Controls</a> ·
  <a href="#run-locally">Run locally</a> ·
  <a href="#reproduce-the-submission">Reproduce</a> ·
  <a href="#project-notes">Project notes</a>
</p>

## Controls

- Scroll or pinch to zoom, drag to pan, and use **Fit** to see the whole mosaic.
- Open a linked tile or use **Parent** and **Child** to move between levels.
- Use **Auto play** to zoom out continuously. Adjust **Speed** to set the pace.

## Run locally

The viewer is static. Place an exported gallery at `web/dist/data`, then serve `web/dist` over HTTP.

```sh
python3 -m http.server 3000 --directory web/dist
```

Open `http://localhost:3000`. The source checkout includes the viewer, tests, and generation code. Gallery packs and model checkpoints are separate artifacts.

Run the viewer tests with `node --test web/tests/*.test.mjs`.

## Reproduce the submission

Both galleries run on one 20 GB GPU. Clone with the PhotoQuilt submodule, because the Pokédex launcher checks its pinned commit.

```sh
git clone --recurse-submodules -b submission https://github.com/hugeson0235/creative_gen
```

**Pokédex** (top level; `Manojb/stable-diffusion-2-base` with our fine-tuned UNet). Follow [Prompt-generated target render](docs/REPRODUCTION.md#prompt-generated-target-render): `scripts/generate_photoquilt_targets.py` samples the 126 targets from prompts and seeds, then `scripts/render_photoquilt_prompt_gallery.py` renders the 128 mosaics. Both need our fine-tuned checkpoint at `models/pokemon-gen1-full`; download it from [Hugging Face](https://huggingface.co/hugeson0235/creativegen-pokemon-gen1-sd2-base-100k) with `hf download hugeson0235/creativegen-pokemon-gen1-sd2-base-100k --local-dir models/pokemon-gen1-full`. Create the environment with Python 3.12 or newer; `requirements.lock` does not install on older versions.

**Marvédex** (`marvedex/`; `stabilityai/stable-diffusion-xl-base-1.0`, no training). Run from inside `marvedex/`; every path in [marvedex/README.md](marvedex/README.md) is relative to that folder.

```sh
cd marvedex
python -m pip install -r requirements-sdxl.txt
bash outputs/joint_link16/run.sh outputs/reproduced
```

The script generates the targets, the five boards and the zoom film, then compares them byte for byte with `outputs/joint_link16/expected.json`.
Prefix the last command with `RECORD=1` to also save the sampler states shown in the write-up's joint-sampling figure and on the poster; recording does not change any output.

## Project notes

- [Training, generation, and reproduction](docs/REPRODUCTION.md)
- [Nested mosaic experiments and evaluation](docs/RESULTS-v4.md)
- [Papers, datasets, and artwork sources](CITATIONS.md)
