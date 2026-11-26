# Pokémon Nested16 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Publish the existing twelve-line/both-method gallery with16×16 children and double-click fit/entry.

**Architecture:** Import independently verified unchanged root pixels/latents into a separate release with explicit donor provenance, then use normal generation for all new children. Extend the existing bounded canvas viewer; calibrate a web-only static encoding within the actual service budget.

**Tech Stack:** Existing Python/PyTorch/diffusers/Pillow pipeline, buildless JavaScript canvas, Playwright and Sites.

**Spec:** `docs/superpowers/specs/2026-11-26-pokemon-nested16-design.md`

## Global Constraints

- New recipe `recipes/gallery-v4-nested16.json`; artifacts/reports under `artifacts/gallery-v4-nested16` and `runs/gallery-v4-nested16`; prior releases untouched.
- Both grids16, native tiles512, maxnodes3, expansion0.0078125, seed42, batch4, DDIM30, CFG7.5, strength0.95, guided0.5/first15, protection0.9, Rec709 channel proxy, no pyramids.
- Preserve selected adapter and actual root/parent PNG/PT bytes. One GPU compute owner. Imported6144roottiles and fresh12288children must be separately reported.
- Reuse current Site identity and its present audience. Credentials stay in session memory/hidden stdin only.
- Exact final archive must satisfy the measured256MiB service cap. Display encoding may change; scientific originals remain intact.

## Review Focus

- Whole-run hashes change with child geometry; imported roots require proven equivalence and explicitly reconstructed identities/provenance.
- All old8×8 child crops are invalid for16×16; selected parent latents and decoded target pixels must stay exact.
- Double-click uses current transformed hit coordinates and cannot enter stale selection or fire after drag/pinch/loading.
- Web resolution/quality changes must be measured and described honestly;24-pair coverage cannot be reduced to fit hosting.
- New bundle/source/publication evidence must bind the actual final bytes without altering historical reports or claiming exact guided regeneration.

### Task1: Verified root import

**Files:** Create `pokemon_mosaic/reuse.py`, `tests/test_root_reuse.py`; update bundle source list only after review.

**Interfaces:** `import_roots(source_release, destination_release, species, method)` consumes loaded releases, verifies donor run and equivalent root inputs, writes create-only recipient root data/run/incomplete manifest plus donor receipt. A CLI supports recipe paths and optional pair selection. No GPU/model loading.

- [x] Write meaningful failing synthetic-backend tests for equivalent import/resume/newchild16, changed prompt/model/sampling/batch/grid rejection, corrupt donor and occupied/overlapping destination rejection.
- [x] Implement explicit import with stock donor verification, exact input comparisons, expected `_tile_spec` identities, unchanged rootPNG/PT bytes and validated target-cache reuse; preserve source and record full provenance.
- [x] Run focused tests, review the change independently and include necessary source/tests in research packaging. Cache-adoption rollback and canonical-coordinate regressions passed; independent spec/quality review is clean. Root import committed9b11215.

### Task2: Double-click fit/entry

**Files:** Modify `web/dist/viewer.js`, `web/dist/app.js`, `web/dist/index.html`, `web/tests/viewer.test.mjs`, `scripts/browser_check.py` and focused browser-check tests if needed.

**Interfaces:** Viewer interaction hit-tests current point; expandable enters child, leaf fits tile, empty canvas fits mosaic. Existing callbacks and controls remain compatible.

- [x] Add failing tests for transformed expandable hit, leaf fit, background fit clearing stale selection, loading/drag/pinch suppression and fit bounds.
- [x] Implement minimal viewer behavior and help text; test actual pointer double-click behavior in browser QA.
- [x] Run viewer/related browser tests and independent scoped review. Fixed live-canvas-size and full-click-sequence drag regressions;30 viewer tests,9 browser-helper tests and actual24-pair browser checks passed. UI committed82ee634 and published as Siteversion5 on existingv3pixels, source d83e83545809a1508058ec57c5205fb95c2453eb. Final newgallery QA remains Task4.

### Task3: Freeze/import/generate the new gallery

- [x] Bind actual donor inventory, selected weights/data/ancestry, controls and source QA in a new recipe; validate predicted24runs/72nodes/18432tiles. Frozen canonical release5459ae91413055edd777592a363dc7e9ed8d03f99ff3657fa9524676a48c9bfd,141metadata bindings; source QA231Python/30viewer on65source files.
- [x] Verify/import all6144roottiles and target cache, recording actual hashes/provenance; donors untouched. All24 imports completed; independent checkpoint compared all12288 PNG/PT files with donor bytes and receipts. Final collector repeats after production.
- [ ] Generate first pair in retained sessions, verify root/parent preservation and inspect new16×16 children before serial bulk generation.
- [ ] Complete remaining runs with progress/device/timing records and distinguish256resumed/512fresh per run.
- [ ] Fully verify all artifacts and collect representative child/native quality reviews, preserving observed model errors.

### Task4: Hosting and research delivery

- [ ] Calibrate display-only encoding on actual samples; measure full export plus tar/gzip budgets and inspect final display quality.
- [ ] Stage final candidate, create matched figure, run all24 browser pairs and double-click scenarios, then freeze exact source inventory.
- [ ] Transfer verified source through bounded prefixes and publish same Site/current audience; confirm actual saved source/version/terminal success.
- [ ] Update results/README and bundle new source/adapters/evidence/observations. Independently audit CRC/every payload/extracted input+lineage/tree before final delivery.
- [ ] Commit reviewed work and stop owned preview/GPU monitor processes. Preserve previous releases.

## Rulings and current state

- Work continues on the existing `feat/pokemon-photomosaic` branch with its large existing artifact/model tree; no workspace move or new checkout is required.
- Current Site audience is public, confirmed09:36UTC on2026-11-26; preserve policyrevision2.
- The user explicitly requested these two behavior changes; implementation details use the existing approved architecture. The user confirmed: leaf double-click fits that tile, background double-click fits the whole mosaic; expandable tiles enter their child.
- No implementation or generation completed when this plan was written.
- Update: all three code components are reviewed and tested; newexporter/packaging source committed5758952. ActualCharizard imports completed256roots per method; first-pair GPUwrapper began10:06UTC, remaining22CPUimports run independently. This is ongoing production, not full-gallery completion.
