# V2 results

The selected adapter has **6,300 cumulative training steps** and supports six evolution lines. On the fixed 12-sample checkpoint panel, mean border-color error decreased **47.3%** from the original 600-step adapter. Visual review found clearer stage features, but colors, anatomy and stage identity remain inconsistent. All twelve mosaics are complete and pass artifact verification: 36 nodes and 1,152 native 512-pixel tiles.

## Training and data

The model is `Manojb/stable-diffusion-2-base`, revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`. Its rank-8 UNet LoRA has **1,659,904 trainable parameters**; original model weights, VAE and text encoder remain frozen. Selected adapter: `models/pokemon-v2-selected/pytorch_lora_weights.safetensors`, SHA256 `88076357e2f3f8b257193fa332fe6ea0f166e97eda4d6a85749c206731759862`.

Training lineage is **600 + 3,900 + 1,800 steps**. The first stage used nine starter images. The expanded stages used learning rates 0.00005 and 0.0001, respectively, at resolution 512; their recorded runtimes were 1,420.55 and 703.79 seconds. These elapsed times include periods of concurrent checkpoint sampling and are not isolated throughput benchmarks. Training used a GRID A100D-20C with approximately 20 GiB available; both expanded-stage records report peak PyTorch allocation/reservation of **1.88/2.01 GiB**. Precision was fp16 frozen weights/autocast with fp32 LoRA/optimizer parameters. These are allocator measurements, not total GPU consumption.

The expanded set contains **54 unique source depictions**, **324 background composites**, and **648 cached variants** including horizontal flips. It covers all three stages of Charizard, Venusaur, Blastoise, Alakazam, Gengar and Dragonite: 18 species total. Three pinned PokeAPI depiction families supply each species; the same six backgrounds are applied uniformly. Native alpha and ordinary SVG rasterization preserve foreground colors without learned matting or generative preprocessing. Source families are not verified independent camera angles; augmentation is not an independent holdout. See `DATA-v2.md` for reproduction and `CITATIONS.md` for sources and unresolved artwork rights.

Background changes concern **generated images only**. Inference requests warm gray, ivory or lavender chosen to contrast with each family; website UI colors remain unchanged. Generated pixels need not match the requested hex exactly.

## Checkpoint comparison and target curation

Seven checkpoints were compared using the same 12 literal positive/negative prompts, seeds, base revision and sampling configuration. Mean normalized RGB absolute error of the outer 16-pixel image border against the requested background fell from **0.315655** to **0.166391**, a **47.3% relative reduction**. This measures border-color agreement, not species recognition or foreground-color accuracy. The panel was used for selection and is not an independent validation set.

Unblinded developer and Codex-assisted inspection favored cumulative 6,300 for clearer wings, flower bud, feathery ears, spoon-like objects, claw hands and serpentine silhouettes. Fixed-seed root panels and ten additional Blastoise prompt probes were then used to curate actual text-only diffusion outputs. No existing source image enters inference.

Selected targets retain material errors: Charizard lacks a tail flame; Alakazam's mustache/head anatomy is unreliable; Gengar's irises are orange; Dragonite has noncanonical wing color and tail texture. Venusaur has a clearly open spotted flower. The selected vector-style Blastoise has paired shoulder cylinders, but crossed arms obscure attachment, muzzles look closed, and the belly is blue-green. Curation improves presentation without establishing consistent recognition or canonical anatomy. Selection, prompts and seeds are recorded in `models/pokemon-v2-selected/selection.json` and `recipes/gallery-v2.json`.

## Native tile pilot

The completed pilot generated **32 native 512-pixel tiles**: two roots, four paired crop coordinates, two strengths and two methods. Strength **0.85** was selected for both final methods because local Charmeleon/Haunter outlines appeared clearer than at 0.65, accepting weaker crop matching.

| Strength | Method | Mean crop MSE64, eight tiles |
|---|---|---:|
| 0.65 | Bootstrap | 0.029247 |
| 0.65 | Guided | 0.016253 |
| 0.85 | Bootstrap | 0.043065 |
| 0.85 | Guided | 0.024672 |

Guidance lowers crop error at both strengths. Errors remain: inherited gray/green colors, close-up framing, misplaced flames, unreliable detached hands and one human-like hand. This small unblinded pilot measures RGB crop agreement, not recognition. Evidence: `runs/pilot-v2/pilot.json` and its contact sheets. A separate full-render spot check found byte-identical bootstrap tiles and visually similar, numerically different guided tiles despite matching crop hashes, prompts, seeds and settings. The exact numerical cause was not isolated; no bitwise cross-invocation guarantee is made. Released assets are verified against their own hashes.

## Final mosaics and runtime

The verified release pairs both methods for six roots, with shared generated targets, seed 42, 30 configured DDIM steps, CFG 7.5 and strength 0.85 (25 retained tile-denoising steps). Guided sampling uses weight 0.5 for five early steps. Each 4096×4096 root uses an 8×8 grid, with two selected 4×4 child expansions at 2048×2048. The complete total is **12 recipes, 36 nodes and 1,152 native tiles**.

| Root | Bootstrap MSE64 | Guided MSE64 | Bootstrap seconds | Guided seconds |
|---|---:|---:|---:|---:|
| Charizard | 0.017930 | 0.008185 | 302.9 | 508.6 |
| Venusaur | 0.028058 | 0.010170 | 302.4 | 443.2 |
| Blastoise | 0.024847 | 0.010755 | 266.6 | 389.3 |
| Alakazam | 0.021732 | 0.006792 | 224.7 | 347.7 |
| Gengar | 0.015262 | 0.004968 | 232.4 | 371.0 |
| Dragonite | 0.013091 | 0.006133 | 164.9 | 267.4 |

MSE64 compares normalized RGB after coarse resizing; it measures reconstruction of the generated target, not species recognition. Guidance lowers this error for all six roots. [Comparison figure](figures/gallery-v2-comparison.jpg) shows targets and both methods at equal display size.

These are recorded per-run elapsed times, not isolated speed benchmarks. The first phase overlapped one bootstrap and one guided worker. A CUDA unspecified-launch failure occurred as Dragonite bootstrap decoded its cached anchor; the peer Alakazam guided worker was cancelled. A fresh CUDA health check and finite saved-latent check passed, and identical-recipe Dragonite bootstrap succeeded alone. The remaining three guided renders then completed sequentially. Alakazam’s final timing covers its resumed invocation (92 new tiles, four reused), excluding the first partial invocation. The exact kernel-error cause was not isolated.

The preflight concurrency probe sampled a 15,578 / 20,480 MiB total-device peak. The subsequent monitor observed 15,734 MiB during the concurrent phase, with at most one worker per method; it stopped at the interrupted parent and does not cover the entire resumed phase. Final per-run PyTorch reserved peaks were 4.47 GiB bootstrap and 9.89 GiB guided. Allocator peaks and sampled total-device memory are different measurements.

Visual review covers all 36 node previews and 57 selected native tiles, with 141 source hashes checked. All 24 child target PNGs match their selected parent tile bytes and RGB pixels. Child mosaics remain approximate reconstructions. Guided generally preserves clearer coarse silhouettes, while seams, repeated figures and patches remain. Local stage identity is inconsistent, particularly Kadabra/Abra and Dragonair/Dratini; missing buds/bulbs, unreliable tails, attached ghost hands, recoloring, cropped/multiple subjects and generated pseudo-logo text persist.

Release recipe SHA256: `8bc91aa14db5bf27479061dcf23fdd5c0315d08f53983030c1b6e81e6e2075a2`. Full artifact evidence: `runs/gallery-v2/verification.json`. Independent visual notes: `runs/gallery-v2/visual-review.json`.

## QA, publication and reproduction

Fresh source checks passed **106 Python tests and 12 viewer tests**. Chromium exercised all twelve served species/method pairs through root → child → parent navigation, decoded native 512-pixel tile painting, keyboard Enter/Backspace, zoom/fit, a delayed-preview race, mobile catalog layout and unavailable-species handling. No page errors or skipped checks were recorded. The report binds actual served catalog/manifest bytes to the release recipe.

The existing owner-private [Evolution Atlas](https://pokemon-evolution-atlas.hugeson0235.chatgpt.site) was successfully published as **version 2** from web source commit `52402b6560764412c9920b04ce0e5beef979ea1d`. The saved deployment archive contains 1,243 files. Source transfer required two pushes after the first exceeded the 64 MiB per-push limit; the final source tree remained byte-identical to browser-tested content. No intermediate source was deployed. Website HTML, JavaScript and CSS are unchanged from v1; only generated gallery assets changed.

`deliverables/gallery-v2-research.zip` packages the selected adapter and both warm-start ancestors, actual training/data records and loss logs, immutable prompt/seed/panel evidence, all twelve run manifests, verification/browser reports, comparison figure and reproduction code. Full generated gallery pixels, raw training images, base weights, optimizer/RNG states and credentials are excluded. Extract it to obtain exact release inputs, install the pinned environment, then run the release generate/stage commands in README. Retraining requires new output paths and new recorded hashes; neither augmentation nor selected examples constitute independent recognition validation. The original `deliverables/research.zip` and `RESULTS.md` remain intact.
