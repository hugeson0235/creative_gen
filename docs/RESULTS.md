# Measured results

Private gallery: [Open the Pokédex](https://pokemon-evolution-atlas.hugeson0235.chatgpt.site). Native publication succeeded from source commit `5b107c017cde628a8d110ef5d878d24951cbf2af`.

Six complete recursive mosaics were generated for Charizard, Venusaur, and Blastoise using both bootstrap and corrected gradient-guided sampling: **18 nodes and 576 native tiles**. Guidance improves coarse reconstruction for all three shared targets. Correct evolution links and parent/child anchors are verified; consistent visual identification of every Pokémon stage is not established.

![Generated targets and paired bootstrap/guided mosaics](figures/gallery-comparison.jpg)

The comparison uses equal 320-pixel panels. Its JSON sidecar binds the figure to the six current manifests, recipes, source images, and output-image hash.

## Training and data

The actual model is `Manojb/stable-diffusion-2-base`, revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`, with a newly trained rank-8 UNet LoRA: **600 steps, 1,659,904 trainable parameters, nine source images**. Original model weights, text encoder, and VAE remained frozen. Training used learning rate 0.0001, resolution 512, seed 2026, and fp16 frozen weights/autocast with fp32 adapter parameters.

Training took **217.02 seconds** on a GRID A100D-20C with approximately 20 GiB available. Peak PyTorch allocation/reservation was **1.88/2.01 GiB**. Adapter SHA256: `9552c12b8383ca977f79bb136a8e19f31463e3f8df9fdc415ddf6a9db92a654e`. Evidence is in `models/pokemon-starters/training.json` and `loss.jsonl`.

The pinned `not-lain/pokemon` dataset supplies one image for each of the nine starter stages. Eighteen cached variants include flips; these are augmentation, not an independent holdout. Captions name the actual species. Preparation records original/prepared hashes and uses ordinary image conversion, not generative preprocessing. Existing training images never serve as inference references.

The uploader declares CC0, but original artwork permissions and synthetic-image history are undocumented. Neither training nor this report certifies course clearance. No withdrawn dataset mirror or external Pokémon LoRA was used.

## Paired generation measurements

Each recipe uses seed 42, 30 configured DDIM steps, classifier-free guidance 7.5, and strength 0.65. Each 4096×4096 root contains 8×8 native 512-pixel tiles; two selected tiles each expand into a 4×4 child. Corrected guided version 2 uses weight **0.5 for five early steps**, comparing decoded predictions against actual generated target-image crops. The UNet score is stopped; gradients traverse the clean prediction and original VAE.

| Species | Method | Recorded runtime (s) | Root MSE64 | Peak reserved (GiB) |
|---|---|---:|---:|---:|
| Charizard | Bootstrap | 70.03* | 0.009244 | 4.47 |
| Charizard | Guided | 340.18 | 0.003862 | 9.89 |
| Venusaur | Bootstrap | 183.75 | 0.008813 | 4.29 |
| Venusaur | Guided | 342.20 | 0.003814 | 9.89 |
| Blastoise | Bootstrap | 178.36 | 0.008307 | 4.29 |
| Blastoise | Guided | 336.16 | 0.003901 | 9.89 |

*Charizard bootstrap resumed 69 tiles and generated 27. Its runtime excludes earlier work and cannot support a method-speed comparison. Other rows generated all 96 tiles. Reserved memory is the PyTorch allocator measurement, not total GPU use. MSE compares RGB images resized to 64×64 in [0,1]; it measures target reconstruction, not recognition.

## Quality, experiments, and checks

The figure preserves recognizable overall silhouettes, especially Charizard. Local tiles include plausible predecessor-stage characters alongside hybrid anatomy, blue/red color shifts, cropped or missing subjects, and generated text/checkerboard artifacts. The original Venusaur target has a closed-bud-like flower, creating earlier-stage ambiguity; Blastoise's cannon anatomy is uncertain. Guidance retains these target limitations. There is no blinded recognition study or independent image validation, so lower MSE does not establish improved species identity.

A superseded wrong-target guidance experiment at weight 2/eight steps produced **76 tiles**. A corrected pilot generated **six tiles** across weights 0.25/0.5 and selected 0.5. Two feature-rich target prompts did not consistently improve stage identity; original targets were retained for the paired comparison. These trials are excluded from the six final recipes.

`runs/gallery-v1/verification.json` passes all six recipes: run identities, visual/tile/checkpoint hashes, guidance crops, exact child anchors and target pixels, pyramids, and shared root targets. **52 Python tests and 12 viewer tests pass.** Final browser QA passed all six root/child/parent flows, native 512-pixel tile painting, keyboard Enter/Backspace navigation, zoom/fit, mobile layout, and unavailable-species handling, with zero page errors (`runs/browser/report.json`). Reproduction commands and pinned dependencies are in `README.md`; figure/archive provenance prevents stale results from being packaged. Cross-hardware bitwise equivalence is not promised.
