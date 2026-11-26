# Evolution Atlas

A Pokémon photomosaic generator and an interactive Pokédex. A Charizard is made of Charmeleon tiles; selected tiles open into Charmeleon mosaics made of Charmander. The same sparse-tree format supports other evolution paths and branches.

Two generation methods share one self-trained LoRA and the same generated global target:

- **Bootstrapped:** upsample a generated clean latent, apply DDIM scheduler noise, then independently denoise predecessor-species tiles.
- **Guided:** add bounded, low-frequency image-space guidance during early tile denoising. Gradients pass through the clean-latent conversion and original VAE; the UNet score is stopped to bound memory. This is an approximation, not an exact reproduction of either guidance paper.

The browser reads exported images. It does not run diffusion or call a commercial model API.

## Nested16 update

The current update makes **both root and child mosaics 16×16**, with native 512-pixel tiles and 8192×8192 logical images. The twelve evolution lines and both methods remain. The new matrix contains 24 runs, 72 nodes and 18,432 tiles: 6,144 verified root tiles reused byte-for-byte from the earlier release and 12,288 newly sampled child tiles. It uses the same adapter trained for 18,300 updates and sampling controls; this update adds no training.

Double-click an expandable tile to enter its child, a leaf tile to fit that tile, or the background to fit the whole mosaic. The complete nested16 gallery is live in [Evolution Atlas](https://pokemon-evolution-atlas.hugeson0235.chatgpt.site) as version6. [Nested16 results](docs/RESULTS-v4.md) records the delivery checks and known visual limits.

The [new recipe](recipes/gallery-v4-nested16.json) is frozen at canonical SHA256 `5459ae91413055edd777592a363dc7e9ed8d03f99ff3657fa9524676a48c9bfd` and binds 141 evidence files. Source QA passed 231 Python tests and 30 viewer tests. All 24 root imports completed and an independent checkpoint checked all 12,288 root PNG/PT files. Every run records 256 resumed root tiles and 512 generated child tiles. Full artifact verification passed all 72 nodes and 18,432 tiles; all 24 browser pairs and double-click scenarios passed on the final display export. The matched comparison figure, exact source-archive checks and native deployment are complete. Final performance verification also passed, including a fresh comparison of all 6,144 reused root PNG/PT pairs against their donors. The [research ZIP](deliverables/gallery-v4-nested16-research.zip) supplies source, selected/ancestor adapters, frozen inputs and delivery evidence. Its independent audit checks payload CRC/hashes and extracted source/input/lineage/tree bindings; generated scientific pixels, base weights, original training images and optimizer states are excluded. The final post-build audit receipt stays outside the ZIP to avoid a circular archive hash.

With the selected weights, external base model and bound evidence available, these commands generate and verify the new scientific artifacts. Verified root import is an optional optimization that additionally requires the actual complete donor pixels and latents; fresh generation does not require those omitted donor pixels. Guided generation is not guaranteed bitwise repeatable.

```bash
.venv/bin/python -m pokemon_mosaic.release generate --recipe recipes/gallery-v4-nested16.json
.venv/bin/python -m pokemon_mosaic.release verify --recipe recipes/gallery-v4-nested16.json
.venv/bin/python -m pokemon_mosaic.release figure --recipe recipes/gallery-v4-nested16.json
.venv/bin/python -m pokemon_mosaic.web_export \
  --recipe recipes/gallery-v4-nested16.json \
  --output artifacts/nested16-display-candidate \
  --report runs/gallery-v4-nested16/new-display-export.json
```

Choose unused candidate/report paths. The nested16 display exporter creates AVIF copies directly from verified native artifacts, with a measured payload guard; `release stage` is the older export path and does not reproduce this update's display encoding. Originals remain PNG/PT. The actual final source archive passed complete payload/CRC checks and the 256MiB service cap; bounded display review records softened fine detail and remaining model errors. The older v3 workflow below remains as its historical recipe and evidence.

## Contextual 16×16 workflow

The selected v3 adapter completed **18,300 cumulative updates: 12,000 more than v2**. The first 6,000-update continuation used foreground/background loss weights 2:1 and seed 2028; the second used 12:1 and seed 2029 on the same data. Both completed with finite losses/gradients and zero skipped optimizer updates. Recorded training times were 2,312.47 and 2,169.31 seconds, including caching and checkpoint writes; the first also includes diagnostic pause/probe effects. [V3 results](docs/RESULTS-v3.md) records the audits, model selection, measured performance and limitations.

The frozen [refined v3 recipe](recipes/gallery-v3-refined.json) covers Charizard, Venusaur, Blastoise, Alakazam, Gengar, Dragonite, Butterfree, Beedrill, Pidgeot, Vileplume, Victreebel and Poliwrath under both methods. Each root has a **16×16 grid** of native 512-pixel tiles at **8192×8192**; two selected tiles open into 8×8 child mosaics. All **24 method runs, 72 nodes and 9,216 tiles** have rendered and passed full artifact verification, with pyramids disabled. All 24 browser navigation pairs passed on the final export, and [private site version 4](https://pokemon-evolution-atlas.hugeson0235.chatgpt.site) deployed successfully from the exact verified source. The [research ZIP](deliverables/gallery-v3-refined-research.zip) supplies source, selected/ancestor adapters and evidence; its scope is described below. The earlier [v3 recipe](recipes/gallery-v3.json) and its unsuccessful large-image trial remain preserved.

[Contextual data preparation](docs/DATA-v3.md) records **36 species, 108 original depictions, six pinned landscape photographs and 1,296 composites** with aligned native-alpha masks. Three depictions per species are reused across scenes and sizes; composites and flips are augmentation, not independent examples or a validation holdout. Opaque character colors are preserved. The normalized weighted denoising loss gives native-alpha foreground pixels greater influence than background pixels.

The actual training stages used these settings. For fresh retraining, choose new output directories and record new identities; rerunning training does not guarantee identical weights or timings.

```bash
.venv/bin/python -m pokemon_mosaic.data_v3 \
  --output data/pokemon-v3 --catalog data/catalog.json \
  --background-sources recipes/background-sources-v3.json
.venv/bin/python -m pokemon_mosaic.train \
  --data data/pokemon-v3 --output models/pokemon-v3 \
  --init-adapter models/pokemon-v2-extra \
  --steps 6000 --rank 8 --learning-rate 5e-5 --resolution 512 \
  --accumulation 1 --seed 2028 --checkpoint-every 1000 --foreground-weight 2
.venv/bin/python -m pokemon_mosaic.train \
  --data data/pokemon-v3 --output models/pokemon-v3-foreground \
  --init-adapter models/pokemon-v3 \
  --steps 6000 --rank 8 --learning-rate 5e-5 --resolution 512 \
  --accumulation 1 --seed 2029 --checkpoint-every 1000 --foreground-weight 12
.venv/bin/python scripts/sample_checkpoints.py \
  --adapter models/pokemon-v3-foreground --panel recipes/checkpoint-panel-v3.json \
  --output runs/panels-v3/foreground-6000
```

The original first stage loaded `models/pokemon-v2-selected`; the command uses its byte-identical `pokemon-v2-extra` parent with its adjacent loss log. The selected final weights are `models/pokemon-v3-foreground/pytorch_lora_weights.safetensors`. A full native review of the two foreground-stage panels covered 72 images against earlier matched controls. Twelve roots were curated from the final 96 candidates. This is an improved prototype with remaining anatomy and stage errors, not a recognition benchmark or a canonical-perfect model.

The final controls use **strength 0.95, fixed UNet batch size 4 and geometric foreground protection 0.9**. Guided tiles use a Rec709-weighted decoded-channel lightness proxy at weight 0.5 over the first 15 denoising steps. Its completed 256-tile Charizard trial shows clearer wings and torso than the earlier RGB-guided setting. This improves macro structure without guaranteeing correct small-Pokémon colors or anatomy. The bootstrap method remains a weaker comparison, and the viewer defaults to guided. [Settings selection](runs/pilot-v3/final-settings-selection.json) records the accepted trial and rejected lower-strength, prompt, rearrangement, exposure and final-latent correction experiments.

Two earlier final-adapter profiling processes tested RGB guidance at weight 0.15 over five steps. Per four tiles, batch-4 means were 2.192–2.194 seconds for bootstrap and 4.756–4.765 for that earlier guided setting. Those timings do not measure the refined 15-step method. Its complete one-node trial took 702.06 seconds including generation, writes and exports, excluding model loading; peak allocation/reservation was 8,362,658,304 / 10,657,726,464 bytes. VAE guidance and final decode remain per item. Allocator peaks differ from total-device usage.

At inference, deterministic rules choose varied forest, shore, meadow, coast, desert or ruins scenery from each **generated** target crop. No training artwork or source photograph enters generation. Actual review covers all 72 node previews and 192 native samples: varied scenes are present, but some backgrounds still wash nearly white and one bootstrap sample is plain white. Stage, anatomy and color errors remain substantial. The [visual aggregate](runs/gallery-v3-refined/visual-review.json) records these failures separately from improvements in large-image readability. Center protection is a geometric heuristic, not learned segmentation. The viewer bounds native-tile requests and decoded-image retention while panning and zooming. **Website colors remain unchanged.**

Guided outputs are not bitwise repeatable, even in singleton/fresh-process tests. Poliwrath's actual pilot root also has small numerical drift from its same-prompt/seed candidate; Charizard matches exactly. Production reuses the actual pilot target latents for these two roots and caches each other root once. Both methods share the saved root target, and verification records actual bytes. Valid saved tiles/anchors must be preserved during repair. Use one GPU compute owner on this host: overlapping training and sampling triggered an unresolved CUDA launch failure.

With the selected weights, ancestor records and bound evidence available, the frozen recipe drives reproduction and export:

```bash
.venv/bin/python -m pokemon_mosaic.release generate --recipe recipes/gallery-v3-refined.json
.venv/bin/python -m pokemon_mosaic.release verify --recipe recipes/gallery-v3-refined.json
.venv/bin/python -m pokemon_mosaic.release stage --recipe recipes/gallery-v3-refined.json
.venv/bin/python -m pokemon_mosaic.release figure --recipe recipes/gallery-v3-refined.json
python3 -m http.server 3000 --directory web/dist
# In another terminal, after Playwright setup described below:
.venv/bin/python scripts/browser_check.py \
  --expected-pairs recipes/gallery-v3-refined.json --output runs/gallery-v3-refined/browser
# Bundle only after rendering, verification, browser QA and final reports complete:
.venv/bin/python -m pokemon_mosaic.release bundle --recipe recipes/gallery-v3-refined.json
```

Canonical release identity: `ed7c96afd030958de3700aade6423866d9fed73a0f77998c0f91a249b78edccf`. The recipe binds 129 metadata evidence files and all selected inputs, including the earlier 93 bindings, historical source snapshot, actual diagnostic reviews and fresh 195-test source verification. Original training images, base weights, optimizer states and full gallery pixels are excluded from the research bundle. Regenerate gallery pixels before running verification in an extracted bundle; guided regeneration need not be bitwise identical. Historical diagnostics use their embedded source snapshot rather than silently adopting the refined implementation.

Independent ZIP validation passed CRC checks, every archived payload hash and a fresh extracted-source/input/lineage preflight: 129 frozen evidence files, five adapters with complete finite/unskipped training logs totaling 18,300 updates, and all 24 run identities. This checks the delivered reproduction inputs and planned tree, not omitted generated pixels. The standalone audit remains outside the ZIP to avoid a circular archive hash.

## Expanded versioned workflow

The v2 workflow covers Charizard, Venusaur, Blastoise, Alakazam, Gengar and Dragonite, including both earlier stages in each line. Generated images use captioned plain backgrounds selected to contrast with the character; website colors are unchanged. [Data preparation](docs/DATA-v2.md) records the 54 source depictions, 324 background composites and 648 cached flip variants separately.

For exact release inputs, extract `deliverables/gallery-v2-research.zip`: it supplies the selected 6,300-update adapter, both warm-start ancestors and immutable evidence metadata. The commands below describe the training stages used. For a fresh retraining run, first train the original 600-step adapter using the baseline instructions below, then use these continuations. Choose new output directories and record new hashes in a new release recipe; training again does not recreate archived timings or guarantee byte-identical weights.

```bash
.venv/bin/python -m pokemon_mosaic.evolution --output data/catalog.json --max-species 151
.venv/bin/python -m pokemon_mosaic.data_v2 --output data/pokemon-v2 --catalog data/catalog.json
.venv/bin/python -m pokemon_mosaic.train \
  --data data/pokemon-v2 --output models/pokemon-v2 \
  --init-adapter models/pokemon-starters \
  --steps 3900 --learning-rate 5e-5 --checkpoint-every 300
.venv/bin/python -m pokemon_mosaic.train \
  --data data/pokemon-v2 --output models/pokemon-v2-extra \
  --init-adapter models/pokemon-v2 \
  --steps 1800 --learning-rate 1e-4 --checkpoint-every 300 --seed 2027
.venv/bin/python scripts/sample_checkpoints.py \
  --adapter models/pokemon-v2/checkpoint-00900 \
  --panel recipes/checkpoint-panel-v2.json --output runs/panels-v2/cumulative-1500
```

Warm-starting loads our completed adapter before creating a fresh optimizer and RNG stream. It differs from `--resume`, which restores an interrupted run's exact optimizer, RNG and unchanged configuration. The stages above continue the original 600 updates by 3,900, then 1,800, for 6,300 cumulative updates. Checkpoint panels compare the same positive/negative prompts and seeds; border-color diagnostics measure background consistency, not species recognition. The six base stages have a separate `recipes/checkpoint-base-panel-v2.json` sampling panel. Root targets can be curated from five recorded text-only seeds per species using `recipes/checkpoint-seeds-panel-v2.json`; an optional `target_seed` in each literal prompt plan records the choice and preserves shared targets between methods. These curated examples do not measure unselected recognition accuracy.

The central `recipes/gallery-v2.json` binds the selected adapter, training/data records, source hashes, resolved prompts and complete species/method matrix. With those selected files available, reproduce and export through:

```bash
.venv/bin/python -m pokemon_mosaic.release generate --recipe recipes/gallery-v2.json
.venv/bin/python -m pokemon_mosaic.release verify --recipe recipes/gallery-v2.json
.venv/bin/python -m pokemon_mosaic.release stage --recipe recipes/gallery-v2.json
.venv/bin/python -m pokemon_mosaic.release figure --recipe recipes/gallery-v2.json
python3 -m http.server 3000 --directory web/dist
# In another terminal, after Playwright setup described below:
.venv/bin/python scripts/browser_check.py \
  --expected-pairs recipes/gallery-v2.json --output runs/gallery-v2/browser
.venv/bin/python -m pokemon_mosaic.release bundle --recipe recipes/gallery-v2.json
```

Generation is sequential by default. `--parallel-methods` prewarms shared targets and permits at most one bootstrap job and one guided job; use it only after measuring available GPU memory. Re-running generation repairs missing/corrupt assets for the identical recipe and rejects changed identities. The v2 bundle contains the selected adapter and both warm-start ancestors, metadata, verification, comparison figure and source; original training images, base weights, optimizer states and full gallery pixels are excluded. It preserves the original `deliverables/research.zip`.

## Setup

Use Python 3.11+ and an NVIDIA CUDA GPU. The tested host uses Python 3.12.3 and a 20-GB GRID A100D-20C; PyTorch 2.5.1 uses CUDA 12.4. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run:

```bash
bash scripts/setup.sh
```

The complete tested dependency set is in `requirements.lock`; direct dependencies are in `requirements.txt`. Model weights are downloaded by Hugging Face if they are not already cached. The exact base is `Manojb/stable-diffusion-2-base` at revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`. No pretrained Pokémon LoRA, ControlNet, refiner, or learned upscaler is loaded. SDXL is a possible future backend, not an implemented/tested training option here.

## Original starter baseline: data and training

```bash
.venv/bin/python -m pokemon_mosaic.data --output data/pokemon --starters
.venv/bin/python -m pokemon_mosaic.evolution --output data/catalog.json --workers 8
.venv/bin/python -m pokemon_mosaic.train \
  --data data/pokemon --output models/pokemon-starters \
  --steps 600 --checkpoint-every 100 --seed 2026
```

The research ZIP already includes the trained adapter, catalog, and training records. After setup, it can generate the gallery directly; preparing images and training again are optional. To retrain from the bundle, choose a new output directory such as `models/pokemon-starters-retrained` and pass that adapter to the generation CLI.

The dataset command pins `not-lain/pokemon` revision `412f75080a8d685d318fea706172009fbc9a7e75`, downloads its 898 labelled images, and selects the nine starter stages for this pilot. It writes source/prepared-image hashes, the dataset card, deterministic captions, and `provenance.json`. The selected species each have **one** source image. Horizontal flips are augmentation, not independent validation. This pilot does not establish robust generation for every Pokémon.

**Dataset provenance:** the repository declares CC0-1.0, but does not document original-artwork permissions or synthetic-image history. The implementation records those facts separately and does not certify course licensing compliance. The withdrawn Lambda Pokémon dataset is not used. A local dataset with documented image permissions can replace this source; see `python -m pokemon_mosaic.data --help`.

The trainer freezes the original UNet weights, text encoder, and VAE. It trains a rank-8 UNet adapter with 1,659,904 parameters and saves standard `pytorch_lora_weights.safetensors`, `training.json`, incremental `loss.jsonl`, and periodic optimizer/RNG checkpoints. Do not reuse an output directory for a different training recipe. Resume a matching checkpoint with `--resume models/pokemon-starters/checkpoint-00100/state.pt`; keep the same original configuration, including total step count.

Only the newly trained adapter is an inference dependency. **Training images never serve as inference targets or tile references.**

## Generate mosaics

```bash
.venv/bin/python -m pokemon_mosaic.generate \
  --species charizard --method bootstrap \
  --adapter models/pokemon-starters --output artifacts/example/charizard/bootstrap \
  --catalog data/catalog.json --grid 4 --tile-size 512 --steps 30 \
  --seed 42 --strength 0.65 --expansion-fraction 0.125 --max-nodes 3

.venv/bin/python -m pokemon_mosaic.generate \
  --species charizard --method guided \
  --adapter models/pokemon-starters --output artifacts/example/charizard/guided \
  --catalog data/catalog.json --grid 4 --tile-size 512 --steps 30 \
  --seed 42 --strength 0.65 --expansion-fraction 0.125 --max-nodes 3 \
  --guidance-weight 0.5 --guidance-steps 5
```

Use the same parent output directory, seed, steps, guidance scale, and tile size to share the exact generated root target between methods. A 4×4 grid gives a 2048×2048 mosaic. The default expansion fraction selects two of its sixteen tiles; `max-nodes 3` permits the root and two children. Children inherit their parent tile's exact clean latent and use the next earlier species. A base-stage species stops recursion. Larger grids and node budgets increase compute and storage.

`strength` controls retained DDIM timesteps, not a FLUX interpolation coefficient. Lower values favor overall structure; higher values give tile identity more freedom. Gradient strength and scheduling also affect this tradeoff. Inspect the actual global image and individual tiles; low reconstruction error alone does not prove Pokémon recognition.

The generator writes atomic per-tile image/latent checkpoints and checks their hashes before resume. Run the identical command to resume; changed configuration or adapter weights require a new output directory. `manifest.json` records the configuration, root recipe, seeds, hashes, selected children, metrics, scheduler, runtime, and GPU allocator peaks.

The original starter gallery uses an 8×8 outer grid and 4×4 nested grids (`--grid 8 --child-grid 4`), two selected child nodes, and corrected pixel-target guidance with weight 0.5 over five early steps. Its bootstrap recipe retains unused guidance fields of 2/8 for compatibility with its original checkpoints; they do not affect bootstrap sampling. Each run has 96 generated tiles. Reproduce the six baseline recipes with:

```bash
.venv/bin/python scripts/generate_gallery.py
```

The script emits progress heartbeats and resumes interrupted jobs. Repeat individual commands for `venusaur` and `blastoise` to build a custom starter gallery. Additional catalog species can be generated with the same CLI, but untrained species quality is not guaranteed. Kanto metadata includes earlier ancestors needed for correct paths, such as Pichu. Form labels in the training source are not silently treated as species IDs.

## Build and view the Pokédex

```bash
.venv/bin/python -m pokemon_mosaic.gallery \
  --catalog data/catalog.json \
  --runs artifacts/gallery-v1/charizard/bootstrap artifacts/gallery-v1/charizard/guided \
         artifacts/gallery-v1/venusaur/bootstrap artifacts/gallery-v1/venusaur/guided \
         artifacts/gallery-v1/blastoise/bootstrap artifacts/gallery-v1/blastoise/guided \
  --output web/dist/data
python3 -m http.server 3000 --directory web/dist
```

Open `http://localhost:3000`. Use search/species selection, the method switch, drag/pinch/wheel zoom, fit/reset controls, expandable tile selection, and parent/breadcrumb navigation. The keyboard tile selector exposes recursive entry without requiring pointer precision. Catalog species without generated assets are explicitly unavailable rather than displaying fabricated results.

Gallery staging validates every referenced asset and copies only generated visual files and public metadata. Its default web export uses quality-95 WebP native tiles and a preview, omitting duplicate full canvases and pyramids; original lossless PNGs/pyramids remain in the generation artifacts. The final v3 hosting export separately uses audited AVIF copies to fit the service's archive limit: native 512-pixel tiles at quality 50/speed 6, 1024-pixel previews at quality 60 and 512-pixel display targets at quality 75. These display copies are lossy; scientific PNGs and latents remain unchanged. The final performance report embeds the export helpers, settings, file hashes and publication evidence. Running generic staging rebuilds the default WebP export. Use `--lossless` to stage originals as well. Latent checkpoints, model weights, training images, and unrelated source files are excluded. Node-local pyramids avoid building an exponentially large recursive bitmap.

The Site is configured in `web/.openai/hosting.json`; the Sites workflow manages its source repository and publication. This is a static gallery, not a live GPU generation service.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests
node --test web/tests/viewer.test.mjs
```

Python tests cover configuration/seeds, source and prepared-data boundaries, branching ancestry, actual DDIM math for epsilon and velocity prediction, sparse recursion, exact child-anchor reuse, resume invalidation, and public asset staging. Node tests cover viewport transforms, hit testing, navigation, malformed manifests, and stale renderer loads/errors. Real GPU smoke runs and training records live under `runs/` and `models/`; generated gallery run metrics live alongside each manifest. Browser QA uses Playwright as a development-only dependency (`requirements-dev.txt`); install it with `uv pip install --python .venv/bin/python -r requirements-dev.txt`, install its Chromium build with `.venv/bin/playwright install chromium` and run `.venv/bin/python scripts/browser_check.py --require-six` against the local server.

Expanded training, sample counts, memory measurements and limitations are recorded in [v2 results](docs/RESULTS-v2.md); [v1 results](docs/RESULTS.md) preserve the original release. Reproduction is scoped to the pinned environment. Guided samples can vary numerically between separate invocations; recipe identities and recorded asset hashes establish release provenance without a bitwise regeneration guarantee.

## Attribution and AI assistance

See [CITATIONS.md](CITATIONS.md) for papers, source code, weights, dataset, and metadata sources. Codex assisted with code, text prompts, qualitative image inspection and seed selection. No LLM/VLM API is called inside the training or generation pipeline, and no LLM-produced image or layout is used as an inference reference.

Pokémon names and characters belong to their respective rights holders. This research prototype is not affiliated with or endorsed by them.
