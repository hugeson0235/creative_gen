# Contextual Pokémon v3 Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development or superpowers:executing-plans task by task. Root owns integration and GPU execution; independent files are delegated.

**Goal:** Deliver twelve evolution lines under both methods at 16×16, with further actual training and varied contextual backgrounds.

**Architecture:** Extend the existing SD2/rank-8 pipeline with contextual training data and hash-bound per-tile scene controls. Retain native512 sampling, sparse recursive anchors, immutable release recipes and the existing private viewer.

**Tech Stack:** existing pinned Python/PyTorch/Diffusers/Pillow/CairoSVG and static JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-26-pokemon-contextual-v3-design.md`; original approved architecture remains authoritative.

## Global constraints

- Pinned SD2 base and self-trained adapter only; no source image at inference.
- Preserve v1/v2 assets, hashes, bundles and default legacy behavior.
- Root16 / child8 / tile512 / expansion_fraction0.0078125 / max_nodes3; both methods for twelve roots.
- Website colors and owner-private Site identity remain unchanged.

## Review focus

- New masks and loss configuration must not silently invalidate old resume identities.
- Context rules must resolve identically during generation, resume and verification.
- Generic ancestry must reject omitted/mismatched stages and archive all required weights.
- Large-grid pan/zoom must bound decoded caches and prevent stale async commits.
- Scene diversity must not be mistaken for validated local species identity.

### Task 1: Contextual data and prompts

Create `pokemon_mosaic/contextual.py`, `pokemon_mosaic/data_v3.py`, `recipes/background-sources-v3.json` and focused tests. Contextual module exports `FAMILIES_V3`, `FEATURES_V3`, a literal prompt-plan factory and pure deterministic per-tile resolution. Dataset preparation accepts pinned depiction bytes and six verified background records, produces two subject sizes, exact alpha masks, captions, source/composite hashes and provenance. Assert all36 stages/108 distinct depictions, unchanged opaque foreground colors, varied background pixels, deterministic crops, balanced counts, unsafe-source rejection and legacy v2 preservation.

- [x] Watch focused tests fail, implement and pass them; visually inspect actual data contact sheets.
- [x] Prepare actual dataset and fixed36-species checkpoint panel.

### Task 2: Foreground-aware continuation

Modify `pokemon_mosaic/train.py`; add `tests/test_training_foreground.py`. Add `foreground_weight` default1 with legacy config serialization; nondefault2 requires validated same-size native alpha masks and hashes. Cache downsampled masks with identical flip transform. Loss is normalized weighted per-pixel denoising MSE; tests pin mask alignment, valid empty/full masks, 2:1 influence, rejected mask mutation, exact default loss and legacy resume identity.

- [x] RED→GREEN focused training tests, then full source suite.
- [x] Train actual6,000-update continuation from selected6,300; retain every1,000 checkpoint and finite loss/gradient records.
- [ ] Complete the evidence-driven additional6,000-update foreground12 continuation from actual12,300, then compare matched36-stage panels before final selection.

### Task 3: Tile controls and complete release ancestry

Modify core/diffusion/generation/verifier/release only through optional versioned controls. Add tests for old hash stability, context-dependent actual tile prompt identity, crop/control validation, geometric foreground-protection gradient behavior, changed-control resume rejection, and arbitrary complete warm-start chains. Package new sources and all ancestors explicitly. Actual generation must pass controlled16×16 crop pilots before the full release is frozen.

- [x] RED→GREEN contracts and full suite.
- [ ] Compare checkpoints and pilot settings; freeze selected adapter/prompt/seed/evidence hashes in `recipes/gallery-v3.json`.

### Task 4: Bounded 8192px viewer

Modify `web/dist/viewer.js` and renderer tests after native Site source opening. Bound decoded tile cache at64–96 and active detail requests at6–8; preserve visibility priority and stale response protection. Tests explore a synthetic16×16 manifest, pan beyond cache capacity, return/refetch, and resolve stale requests after selection changes.

- [x] RED→GREEN renderer tests, then all viewer tests.

### Task 5: Actual gallery and delivery

- [ ] Profile actual native512 peak memory; render24 complete recipes /72 nodes /9,216 tiles in retained sessions with resume and progress evidence.
- [ ] Verify every artifact and shared root; inspect representative native root/child tiles for all12 lines.
- [ ] Stage generated assets, create matched comparison figure, run complete24-pair browser QA and fresh whole-change review.
- [ ] Publish only final verified tree to the same private Site using staged source transfers below64MiB per push.
- [ ] Write actual `docs/DATA-v3.md` / `docs/RESULTS-v3.md`, validate archive CRC/payload hashes/extracted preflight, commit source/docs and stop owned preview/GPU processes.

## Progress

Initial v3 recon is complete. Prior v2 actual times imply approximately3.6–6.8 hours for the expanded guided lane before changes; this is an estimate, not a completed run. GPU is idle and the existing feature branch is clean. No new integration branch or approval gate is needed for this requested iteration.

The implementation and actual1,296-composite dataset are committed in72e3420. Independent reviews passed150Python/18viewer tests, with exact legacy training/run identities retained. Training6000additional updates is running with masks2:1 from the6300parent; fixed36baseline and28tilecrop pilot are complete. A subsequent optional `pyramids:false` extension passed154Python tests and removes unused exports. Fixed-group UNet batching is being implemented and requires actual GPU profiling before production selection. Native512 output and serial per-item VAE guidance/decode remain required.

The first contextual stage completed6,000 finite/unskipped updates at foreground2, actual cumulative12,300. Full matched native-image review rejected both+3000/+6000 for final selection despite richer scenery: defining wings/flames, plant stages, crests and spirals remained unreliable. A bounded second6,000-update stage is running at foreground12, same data/LR5e-5, seed2029, initialized from actualv3; planned cumulative18,300. This is an objective adjustment supported by image evidence, not a claim that additional steps guarantee recognition. CPU input preflight passed identity21908df904ed5ea0423e27b20a277716b731e320cc5db20b094c42d35b7902bc.
