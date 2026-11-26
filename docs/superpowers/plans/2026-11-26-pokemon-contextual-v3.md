# Contextual Pokémon v3 Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development or superpowers:executing-plans task by task. Root owns integration and GPU execution; independent files are delegated.

**Goal:** Deliver twelve evolution lines under both methods at 16×16, with further actual training and varied contextual backgrounds.

**Architecture:** Extend the existing SD2/rank-8 pipeline with contextual training data and hash-bound per-tile scene controls. Retain native 512-pixel sampling, sparse recursive anchors, immutable release recipes and the existing private viewer.

**Tech stack:** existing pinned Python/PyTorch/Diffusers/Pillow/CairoSVG and static JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-26-pokemon-contextual-v3-design.md`; the original approved architecture remains authoritative.

**Current state:** Training, data, viewer, all 24 refined renders, full artifact verification and final AVIF served-browser QA are complete. The same owner-private Site successfully deployed saved version 4 from source `9d81d8a0072117e49632b91c21497d5dbc3d60a3`. The final research ZIP passed independent CRC, every payload hash and extracted source/input/lineage/tree preflight. The first frozen recipe is preserved, but its actual 16×16 Charizard roots failed macro readability. A complete-root lightness-guidance trial improved macro readability and supplied the selected controls for the separate refined recipe. Remaining visual failures are documented in the results.

## Global constraints

- Use the pinned SD2 base and self-trained adapter only; no source image enters inference.
- Preserve v1/v2 assets, hashes, bundles and default legacy behavior.
- Use a 16×16 root, 8×8 children, 512-pixel tiles, expansion fraction 0.0078125 and at most three nodes per recipe; include both methods for twelve roots.
- Preserve website colors and the same owner-private Site identity.
- Keep one GPU compute owner on the tested host; retain valid saved tiles and anchors during resume.

## Review focus

- New masks and loss controls must preserve old resume identities when absent/defaulted.
- Context rules must resolve identically during generation, resume and verification.
- Generic ancestry must reject omitted/mismatched stages and archive all required weights and loss records.
- Large-grid pan/zoom must bound decoded caches and prevent stale asynchronous commits.
- Scene diversity and texture statistics must not be mistaken for validated species identity.
- Literal prompts and seeds bind selection inputs; actual generated hashes bind outputs without a bitwise regeneration guarantee.

### Task 1: Contextual data and prompts — complete

Implemented `pokemon_mosaic/contextual.py`, `pokemon_mosaic/data_v3.py`, `recipes/background-sources-v3.json` and focused tests. Contextual plans contain literal stage features and deterministic per-tile scene resolution. Actual preparation uses six licensed/pinned landscape photographs, preserves opaque character colors, and records original depictions, aligned native-alpha masks, scene crops, sizes, captions and source/composite hashes.

- [x] Observe focused test failures, implement and pass them; inspect actual source/contact sheets.
- [x] Prepare the balanced actual dataset: 36 stages, 108 distinct original depictions and 1,296 composites/masks, with 2,592 cached flip variants.
- [x] Audit same-size L masks, source safety, deterministic preparation and pinned-tokenizer captions: maximum 52 of 77 tokens, zero truncation.
- [x] Prepare the literal matched 36-species panel and contextual predecessor plans.

### Task 2: Foreground-aware continuation — complete

Implemented normalized native-alpha-weighted denoising MSE, validated mask hashes and aligned image/mask flips. The default weight 1 retains legacy identity/loss behavior. Nondefault training weights validate and cache area-downsampled masks. Focused tests cover alignment, empty/full masks, weighting, mutation rejection and legacy resume/config behavior.

- [x] Pass focused training tests and the integrated source suite.
- [x] Complete 6,000 actual updates from the 6,300-update v2 parent at foreground/background weights 2:1, learning rate 5e-5 and seed 2028; cumulative count 12,300.
- [x] Complete the bounded second 6,000 updates from that model at weights 12:1, learning rate 5e-5 and seed 2029; cumulative count 18,300, or 12,000 updates since v2.
- [x] Audit both stages: each has 6,000 consecutive finite loss/gradient records, zero skipped updates, 256 finite/updated adapter tensors and six valid checkpoints. Recorded stage times are 2,312.47 and 2,169.31 seconds, with documented caching/checkpoint and first-stage pause/probe effects.
- [x] Inspect all 72 native images from the two foreground-12 panels against earlier matched controls. Select `models/pokemon-v3-foreground` as the stronger prototype, retaining documented stage/anatomy errors and opposing regressions.

Training records and audits are complete. Increasing foreground weight is not isolated from the additional updates and changed seed, and the selected model is not a formal recognition result or a canonical-perfect generator.

### Task 3: Tile controls and complete release ancestry — complete

Implemented optional versioned context, geometric center protection, fixed-group UNet batching, pyramid control and complete warm-start lineage packaging. Legacy behavior/hashes remain stable when new controls are absent. Context prompts and controls participate in generation, resume and verification identities; per-item VAE guidance and final decode remain serial.

- [x] Pass contract, ancestry, resume, batching and default-compatibility tests. The source QA record reports 184 Python and 20 viewer tests passing.
- [x] Generate and review the final 96 root candidates: twelve roots × two scenes × four seeds. Record twelve choices and exact literal plans in `runs/gallery-v3/root-selection.json` and `runs/gallery-v3/curated-prompt-plans.json`.
- [x] Complete the 80-tile native selected-root pilot for Charizard/desert/3033 and Poliwrath/lake/3031. Select strength 0.95, guided weight 0.15 and geometric protection 0.9 as a cross-crop compromise; preserve remaining flame/eye/limb/ring failures.
- [x] Profile the final adapter in two actual processes at singleton and batch 4. Batch-4 means are 2.192–2.194 seconds per four bootstrap tiles and 4.756–4.765 for guided; peak allocation/reservation is 2.890/3.969 GiB and 7.788/9.707 GiB respectively. These are limited sampling/decode probes, not full-gallery or total-device measurements.
- [x] Record fixed-shape bootstrap repeatability, singleton-versus-batch differences, and nonbitwise guided repeats/fresh-process results. Record small Poliwrath root drift and reuse actual pilot root latents in the shared production target cache.
- [x] Freeze `recipes/gallery-v3.json`, selected adapter/prompts/seeds/settings and 93 metadata evidence files. Canonical release identity: `51815d994435fdff47e459133c9c38ab9556f0067eb596cb0a8db4edbc235c20`.

The first frozen plan contains 24 recipes, 72 nodes and 9,216 tiles, with batch 4 and pyramids disabled. Its complete bootstrap tree and guided outer root failed the large-image readability check, so it is not accepted for bulk production. Lower-strength, assignment, exposure, wide/illumination and final-latent correction diagnostics did not resolve this tradeoff. The subsequent complete 256-tile lightness-guided root improved the silhouette and is selected as a usable prototype, with remaining native color/anatomy errors. A complete bootstrap0.85 root improved macro blocks but worsened selected recursive-parent colors, so bootstrap remains0.95. All experiments retain distinct paths.

Both methods share each cached root target. Charizard's pilot target matches its candidate exactly; Poliwrath's image/latent hashes differ slightly despite identical prompt/seed, with approximately 1.08/255 mean absolute channel difference. Other roots are cached once on first production generation. Candidate hashes remain selection evidence; actual production hashes must be checked separately.

### Task 4: Bounded 8192-pixel viewer — complete

Updated the viewer after opening the native Site source. It retains at most 64 decoded tile references and eight active detail requests, prioritizes the current viewport and rejects stale request completions. Tests cover a synthetic 16×16 manifest, panning beyond capacity, return/refetch and selection changes. Website colors remain unchanged.

- [x] Pass renderer regressions and all viewer tests.
- [x] Complete separate read-only asynchronous request/cache review.

### Task 5: Actual gallery and delivery — complete

The model, selection, native crop pilot and fresh-process profiling are complete. The refined recipe is frozen at `ed7c96afd030958de3700aade6423866d9fed73a0f77998c0f91a249b78edccf`, with 129 metadata bindings. Common strength 0.95, batch 4 and protection 0.9 remain; guided uses context version 2, a Rec709-channel proxy, weight 0.5 and the first 15 steps. Default RGB/legacy identities remain unchanged. Fresh actual-source verification passed 195 Python tests in 55.200 seconds and 20 viewer tests; guided is the viewer default. The first Charizard pair completed under `artifacts/gallery-v3-refined` and received actual node/native review. Partial repair passed: one replacement,383 resumed tiles, original four-item batch sampled,1,149 other tile files and all logical anchors unchanged. All twelve lines completed serially. Full verification passed every node and tile; visual review covered all 72 node pairs and 192 native samples, retaining significant stage/anatomy/background failures. The 24-pair browser report passed with no page errors or skipped checks. The delivery checklist below records completed work and the remaining publication/archive steps:

- [x] Render all 24 recipes / 72 nodes / 9,216 tiles in retained sessions, with resume and actual timing/device-memory evidence.
- [x] Verify every artifact and shared target/child anchor; inspect batched native root/child tiles for all twelve lines and exercise actual selected-adapter interruption/repair behavior.
- [x] Stage generated assets, create the matched comparison figure, run complete 24-pair browser QA and a fresh whole-change review.
- [x] Publish the verified tree to the same private Site using staged source transfers below 64 MiB per push. Final AVIF source used seven prefixes of at most 40 MiB; the exact 241,887,678-byte gzip archive deployed as version 4 with owner-only access unchanged.
- [x] Finalize gallery measurements in `docs/RESULTS-v3.md`, validate ZIP CRC/payload hashes and extracted reproduction preflight, commit source/docs and stop owned preview/GPU processes. The final 49,896,850-byte research ZIP has SHA256 `dbd4b5b3009e44ae96203b42100fd86cde9db6fe9ad0ad73488869adbd6e4cb1`; independent audit passed all 291 members/290 payload hashes, all 129 frozen bindings, five finite adapters/logs totaling 18,300 actual updates, and all 24 run identities/72 planned nodes/9,216 tiles. The audit remains external to avoid circular hashes. The owned HTTP server exited cleanly; the GPU observer had already stopped with an empty compute-app query.

## Progress and evidence

Completed training, selection and probes are documented in `docs/DATA-v3.md` and `docs/RESULTS-v3.md`. The selected adapter is `models/pokemon-v3-foreground/pytorch_lora_weights.safetensors`, SHA256 `6321e900d4b5900c56af693d911cc68f8fd0e4aef64e6664d99238d0b7be6eaa`. Its actual training identity is `21908df904ed5ea0423e27b20a277716b731e320cc5db20b094c42d35b7902bc`.

The frozen evidence includes both finite-training audits, six matched fixed panels and native reviews, both 96-candidate panels/reviews, the selected 80-tile pilot, original/fresh final-adapter profiles, root/settings selection and actual root-target reuse. These are curated training-domain and engineering observations, not independent recognition validation. Full-gallery completion, visual acceptance, browser coverage, publication and archive validation must be recorded only after the corresponding Task 5 work finishes.
