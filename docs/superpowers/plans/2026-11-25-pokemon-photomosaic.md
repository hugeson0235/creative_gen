# Pokémon Photomosaic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a Pokémon LoRA, generate sparse recursive mosaics with two methods, and deliver an explorable Pokédex website.

**Architecture:** A Python offline pipeline owns training and deterministic generation. A buildless static viewer consumes a versioned catalog and per-node artifact manifest. Both methods use the same trained SD2 base, generated targets, and seed derivation.

**Tech Stack:** Python 3, PyTorch/CUDA, Diffusers 0.35.1, PEFT, Pillow, PyArrow; HTML/CSS/JavaScript; private Sites hosting.

**Spec:** `docs/superpowers/specs/2026-11-25-pokemon-photomosaic-design.md` (approved by user).

## Global Constraints

- Exact base: `Manojb/stable-diffusion-2-base`, revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`.
- Newly trained rank-8 UNet LoRA; no downloaded Pokémon adapter or external inference image.
- Dataset: `not-lain/pokemon`, revision `412f75080a8d685d318fea706172009fbc9a7e75`; record declared CC0 and undocumented underlying provenance separately.
- Both bootstrapped and gradient-guided methods; generated parent tile is its child's anchor.
- Sequential tile inference and decoding on the actual 20,480-MiB GPU.
- Initial gallery: the three Kanto starter lines, both methods; do not mislabel failed or ungenerated results.

## Review Focus

- A species with no predecessor terminates cleanly; a branch never chooses an unrelated predecessor.
- A resumed run rejects artifacts from changed configuration/model hashes.
- A nested node's anchor is the actual parent tile, not a freshly sampled target.
- Broken/missing assets and stale asynchronous viewer loads cannot leave misleading images or navigation.
- Invalid dimensions, recursion fractions, and excessive node budgets are rejected before expensive GPU work.

---

### Task 1: Runtime and deterministic contracts

**Files:** `pyproject.toml`, `requirements.txt`, `.gitignore`, `pokemon_mosaic/__init__.py`, `pokemon_mosaic/core.py`, `tests/test_core.py`.

**Interfaces:** `stable_seed(master: int, *parts: str) -> int`; `file_sha256(path: Path) -> str`; `atomic_json(path: Path, value: dict) -> None`; `MosaicConfig` dataclass with model/revision, steps, guidance, strength, grid, tile_size, expansion_fraction, max_nodes, method and seed; `.validate()` and `.fingerprint() -> str`.

- [ ] Write failing tests for stable independent seeds, changed-config fingerprints, and invalid grid/fraction/budget inputs.
- [ ] Run `python -m unittest tests.test_core` and confirm missing-module failure.
- [ ] Implement contracts and pinned runtime/dependency setup; initialize the previously empty Git repository.
- [ ] Run the tests and a real CUDA import/memory probe.
- [ ] Commit the contracts and setup.

### Task 2: Dataset preparation and evolution metadata (independent agent)

**Files:** `pokemon_mosaic/data.py`, `pokemon_mosaic/evolution.py`, `tests/test_data.py`, `tests/test_evolution.py`.

**Interfaces:** `prepare_dataset(output: Path, species: list[str] | None = None) -> dict` exports `images/`, `metadata.jsonl` records `{file_name,text,species,source_sha256}`, and `provenance.json`; callable as `python -m pokemon_mosaic.data --output ... [--species ...]`. `fetch_catalog(output: Path) -> dict` caches PokeAPI species/evolution metadata without image assets; `predecessor_path(catalog: dict, species: str) -> list[str]` returns evolved-to-base names. Catalog JSON: `{schema_version:1,species:[{id,name,display_name,types,predecessor,evolution_chain:[names]}]}`; base predecessor null. Initial fallback includes the three starters plus a branch/base edge case and accurately records its coverage.

- [ ] Test label normalization, actual source-byte hashes, unsafe/corrupt image rejection, ancestry order, and branch/base behavior.
- [ ] Verify failing tests before implementing.
- [ ] Implement pinned download and local dataset support with honest provenance; do not mirror the withdrawn dataset.
- [ ] Run tests and prepare the real starter training set, reporting image counts and provenance limitations.
- [ ] Commit only source/tests, never downloaded training images.

### Task 3: Training adapter

**Files:** `pokemon_mosaic/train.py`, `scripts/setup.sh`, `tests/test_training_config.py`.

**Interfaces:** CLI `python -m pokemon_mosaic.train --data PATH --output PATH --steps N --seed N`; output standard Diffusers `pytorch_lora_weights.safetensors`, `training.json`, incremental JSONL loss log, periodic checkpoints, pinned source provenance. Reuse the Apache-licensed official Diffusers v0.35.1 LoRA training approach or vendor its script with attribution, rather than introducing an unrelated training model.

- [ ] Test configuration validation and source/model/dataset hash recording without requiring GPU.
- [ ] Implement the rank-8 UNet adapter training with frozen base/encoders/VAE, fp16 mixed precision, and checkpointed activations.
- [ ] Run a tiny real CUDA training smoke and confirm only LoRA parameters change and saved weights reload.
- [ ] Train the starter adapter for a measured, recorded run; inspect named-species outputs and adjust bounded settings if needed.
- [ ] Commit training implementation and record reproducible run commands.

### Task 4: Diffusion backend and sparse mosaic export

**Files:** `pokemon_mosaic/diffusion.py`, `pokemon_mosaic/generate.py`, `pokemon_mosaic/export.py`, `tests/test_diffusion_math.py`, `tests/test_generation.py`.

**Interfaces:** backend loads approved model/adapter and exposes `sample_target(prompt, seed) -> Tensor`, `sample_tile(anchor, prompt, seed, config) -> Tensor`, and `decode(latent) -> PIL.Image`. CLI `python -m pokemon_mosaic.generate --species charizard --method bootstrap|guided --adapter PATH --output PATH [grid/steps/seed/recursive options]`. Artifacts contain `manifest.json` with `{schema_version:1,root_id,method,species,config,metrics,nodes:{id:{id,species,tile_species,parent_id,parent_tile,anchor_sha256,width,height,grid,preview,target,tiles:[{row,col,image,seed,child_id}],pyramid}}}`. Relative asset paths resolve from manifest directory. Node `parent_tile` is `[row,col]` or null. Pyramids record `{tile_size,width,height,levels:[{level,width,height,columns,rows,path_template}]}` and use `{x}/{y}` substitutions. Root target latents can be shared between both methods via a target cache keyed by model/adapter/prompt/seed/dimensions.

- [ ] Test scheduler clean-prediction math against epsilon and velocity formulas; test deterministic sparse selection, base-stage stopping, budgets and stale cache invalidation with a fake backend.
- [ ] Implement scheduler-correct noising/denoising and stabilized low-frequency gradient guidance; reject nonfinite updates.
- [ ] Implement node-local atomic resume, per-tile latent storage, generated child-anchor reuse, CPU assembly and image-pyramid export.
- [ ] Run a real 2-by-2 root plus child for each method and profile peak VRAM.
- [ ] Generate the starter gallery for both methods, inspect actual images, and export catalog entries with `{species,method,manifest,preview}` under `gallery`.
- [ ] Commit source/tests and small run metadata, excluding heavy checkpoints.

### Task 5: Pokédex viewer (independent agent)

**Files:** `web/dist/index.html`, `web/dist/styles.css`, `web/dist/app.js`, `web/dist/viewer.js`, `web/tests/viewer.test.mjs`.

**Interfaces:** read `data/catalog.json` with Task 2 catalog fields plus `gallery:[{species,method,manifest,preview}]`; paths relative to the catalog JSON. Gallery manifests follow Task 4. Implement fit/pan/zoom, child tile entry, parent navigation, method/species selection, search, keyboard/touch interaction and responsive controls. Export pure viewport/hit-test helpers from `viewer.js` for Node tests. No generated fake Pokémon artwork or source training images in the delivered gallery.

- [ ] Write failing tests for viewport coordinate transforms, tile hit testing, bounds, and ancestry transitions.
- [ ] Implement the accessible static viewer with loading/missing-asset states and cancellation/generation-token protection for stale loads.
- [ ] Run Node tests and syntax checks.
- [ ] Integrate the actual generated manifests; verify root/child/parent navigation and missing entries, with browser QA if available.
- [ ] Commit viewer source/tests.

### Task 6: Integration, documentation and deployment

**Files:** `README.md`, `CITATIONS.md`, `scripts/build_gallery.py`, `runs/*/summary.json`, `web/.openai/hosting.json`.

**Interfaces:** build script copies only generated gallery assets/catalogs into `web/dist/data`, never training images/model weights. README supplies environment, download/training, both-method generation, recursion controls, local serving and gallery extension commands.

- [ ] Test that export staging rejects missing assets and excludes checkpoint/training data.
- [ ] Run the complete test suite, artifact/manifest validation and actual GPU-memory checks; independently review code for defects.
- [ ] Write factual training/generation results and unresolved quality/licensing/QA limitations; cite papers, code, checkpoints, dataset and PokeAPI.
- [ ] Follow Sites source synchronization/packaging and private publication; verify the native deployment result and attach/open the returned URL.
- [ ] Commit final reviewed source and provide the real site URL, trained adapter location, and concise validation evidence.

## Execution

User has approved implementation. Root owns shared contracts, training, diffusion, integration and Site operations. Dataset/catalog and viewer implementations can run in parallel against the contracts above; use fresh review for correctness. No additional implementation approval is needed.
