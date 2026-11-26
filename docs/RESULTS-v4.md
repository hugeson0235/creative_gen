# Nested16 gallery results

This update implements the user's request for 16×16 subimages and double-click fit/entry. All 24 renders, full artifact verification, final browser checks and source-archive validation are complete. The gallery is live as Siteversion6, and final performance verification passed. The research package and independent audit procedure are recorded below. Earlier v3 artifacts and delivery remain preserved.

## Fixed controls and coverage

The selected adapter is unchanged: `models/pokemon-v3-foreground/pytorch_lora_weights.safetensors`, SHA256 `6321e900d4b5900c56af693d911cc68f8fd0e4aef64e6664d99238d0b7be6eaa`. It has18,300 cumulative optimizer updates, including12,000 added in v3; this update adds no training.

Both methods use DDIM30, re-noising strength0.95 (28 retained timesteps), CFG7.5, native512-pixel tiles and UNet batches of four. Guided sampling retains image-gradient weight0.5 over the first15 retained steps, the Rec709-weighted decoded-channel proxy and geometric foreground protection0.9. Bootstrap applies no image-gradient guidance.

The completed matrix retains twelve evolution lines and both methods: 24 runs, 72 nodes and 18,432 tiles. Every root and child has a16×16 grid and8192×8192 logical dimensions. Two selected root tiles, (2,6) and (12,3), expand; sparse recursion and the three-node limit remain.

## Verified root reuse

Changing child geometry changes the release/run identity. The new explicit import API verifies complete donor runs, proves equivalent root sampling inputs, reconstructs recipient identities from actual anchors/crops/prompts/seeds and copies root tile PNG/PT bytes unchanged. It copies no old8×8 child outputs. The destination manifest remains incomplete with empty generation metrics until ordinary generation runs.

The actual donor inventory binds all 6,144 reusable root tiles, 18,528 root files and 6,022,130,604 bytes. All six inference source file hashes match the donor QA snapshot. All 24 imports completed, and an independent checkpoint verified all 12,288 root PNG/PT files for 6,144 tiles against their frozen donor bytes. The actual new sampling count is 12,288 child tiles; 6,144 reused roots are reported separately. The final performance collector repeated full stock verification of all24 runs and compared every one of the6,144 root PNG/PT pairs against its actual donor; all passed. Normal generation can rewrite a node's torch archive serialization while preserving its logical anchor hash; tile PNG/PT preservation is checked independently.

Focused synthetic tests exercise both methods, normal resume into16×16 children, exact root bytes and shared targets, changed-input/corruption rejection, no-clobber publication and shared-cache failure safety. Final consolidated source verification passed231 Python tests and30 viewer tests, and binds65 tested source files. The frozen source-verification report is recipe evidence.

## Double-click interaction

Expandable tile: enter and automatically fit its child. Leaf tile: fit that tile. Empty canvas: fit the whole mosaic and clear selection. Keyboard navigation, buttons, pan/pinch, palette and bounded detail loading remain.

Actual browser testing reproduced a pending-layout error: selection grew the canvas from 541 to 548 CSS pixels before ResizeObserver ran, causing a 3.5-pixel fit-center error. The fix measures current dimensions before fitting. A native click-sequence latch also rejects first-press drag followed by a clean second press; rejected gestures retain selection. The fixed source passed 30 renderer tests and nine browser-helper tests. Final browser QA on the new gallery passed all 24 pairs and served manifest bindings with no page errors or skipped checks. It exercised child entry, root/child leaf fit, background fit, trusted drag and held-preview loading suppression, and actual native512 detail rendering.

## Display encoding

The existing service has an actual256MiB archive limit. A measured96-image codec study plus all72 existing previews/targets supports native512AVIF quality30,1024-pixel previews at quality50 and512-pixel display targets at quality60, speed6/RGB/4:2:0/full range. Minified browser metadata retains coordinates, image/child links and original/display image hashes; full scientific metadata stays in generation artifacts and research evidence.

The historical planning projection was 239,546,690 bytes raw and 258,701,968 bytes including estimated USTAR overhead, based partly on old 8×8 child samples. Actual complete-gallery export and source-archive measurements below replace that estimate. Quality30 fit; the quality25 fallback was unnecessary. AVIF softens fine background texture and does not repair anatomy, stage, color or plain/washed-background errors. Original PNGs and latents remain untouched.

## Delivery status

The same [Site](https://pokemon-evolution-atlas.hugeson0235.chatgpt.site) is live as version6 from source `03ab0f3b93115b7b79af5de871ecc3c07835f15b`. Native deployment succeeded, and fresh before/after Site reads confirm the public audience, policy revision2 and audience counts/roles were preserved. Six bounded source-upload batches and both clean source checkouts match the frozen browser-tested inventory. The exact transfer archive passed its pre-Save gate. The frozen recipe is canonical SHA256 `5459ae91413055edd777592a363dc7e9ed8d03f99ff3657fa9524676a48c9bfd`, with 141 metadata bindings. Final performance verification passed; research packaging and independent audit are recorded below. Version5 remains separate historical evidence for the earlier gallery.

The final native publication record is `runs/publication-v4/native-publication.json`, SHA256 `db0ee7531efa5717b8f484bbc07a7ad7859b0e9f1167ea6cd4593df6898a43c5`. All24 browser pairs passed on the exact local files bound to the uploaded source. An additional anonymous shell request to production was denied by Cloudflare with HTTP403/error1010; production bytes were not independently compared by that client.

The actual Charizard pair finished successfully before the remaining serial queue started. Each method resumed 256 root tiles, sampled 512 new child tiles and recomputed zero cached tiles. Full subset verification passed for six nodes and 1,536 tiles. A separate acceptance check compared all 1,024 root PNG/PT files with the actual donors after generation. Recorded generation/write/export time was 417.43 seconds for bootstrap and 1,440.05 seconds for guided; model loading is excluded from these per-run times. The retained first-pair process took 1,922.56 seconds, including loading and verification. CPU work overlapped, so these are actual operation timings rather than isolated throughput measurements.

Actual first-pair visual review covered both methods' three targets/previews at 256 and 512 pixels and all 16 selected native samples individually. Guided preserves a more coherent Charizard silhouette and red Charmeleon/cream-belly structure in the children. Bootstrap remains a weak macro baseline dominated by repeated small figures and scene bands. Oversized or detached flames, duplicated tails, simplified limbs, incorrect colors, floating feet and nearly blank or washed-out backgrounds remain. Structural integrity is a separate finding from these qualitative model failures. This first-pair review has a narrower scope than the complete gallery review below.

## Complete gallery checks

Full native verification passed all 24 runs, 72 nodes and 18,432 tiles; its report SHA256 is `e0b7c5184a85cb8e104b7605ddf528f742688587d37cb1779dfef209ef0aab61`. Every run records 256 resumed root tiles, 512 newly generated/sampled child tiles and zero recomputed cached tiles. All root and child grids are 16×16.

The retained bulk process completed with exit0 in 24,321.26 seconds. Summed generation/write/export time across all 24 invocations is 25,445.83 seconds, including the initial pair and excluding model loading from those per-run times. The independent device monitor stopped cleanly with 5,287 samples and a 10,652MiB peak; a successful empty compute-app query followed generation and monitor exit. These measurements include overlapping CPU work and are not isolated throughput benchmarks.

Actual visual review covers all 72 target/preview comparisons at both overview scales and 192 individually viewed native originals: 48 reused root samples and 144 newly generated child samples. Three method reviews are `weak_baseline`, three `prototype_with_limits`, and eighteen `material_issue`. These are qualitative review dispositions, not an estimated failure rate or recognition accuracy. Guided macro shapes are generally clearer in the selected comparisons, while repeated strips, stage blends, malformed faces/limbs/tails, cropping, excessive contrast and blank or washed-out scenery remain. Integrity verification does not certify canonical Pokémon anatomy or realistic backgrounds.

## Actual display export and archive

The complete q30 export passed its payload guard: 18,602 files, including 18,432 native512 AVIF tiles, 72 preview1024 AVIFs and 72 target512 AVIFs. Actual gallery data is 225,797,399 bytes (215.34MiB); with the fixed 1MiB shell reserve it is 216.34MiB, within the 236MiB guard.

The exact final transfer archive measures 217,865,161 compressed bytes, 240,271,360 uncompressed tar bytes and 225,850,484 static payload bytes, all below 268,435,456 bytes (256MiB). Validation streamed all 18,606 static files plus normalized hosting metadata, checked every static payload against the frozen inventory, read gzip through EOF/CRC and verified complete tar padding. This establishes archive integrity and size before native Save; it does not establish deployment success.

The final display review actually viewed14 native comparisons across all12 families, two preview comparisons, one target comparison and two preview detail cards. All12 earlier child-study samples match the final original and encoded bytes exactly. Q30 keeps broad contours/colors while softening or blocking scenery and small details; sampled q50 previews preserve the macro arrangement with less tile detail. Source washout, cropping, wrong stages and malformed anatomy remain. The report is a bounded display review, not an exhaustive recognition result.

## Final performance evidence

The actual final collector completed successfully: `runs/gallery-v4-nested16/performance.json`, SHA256 `fe210873117978d2f4e07dc61c66f6ac1249cdcad88cb9ae39e4a69c60cfecd8`. It rechecked all24 complete runs/72nodes/18,432tiles, all48 child-anchor/parent-pixel relationships and all6,144 imported root PNG/PT pairs against their donors. It also binds the actual five-stage18,300-update lineage, generation/device records, final source snapshot, complete deployment archive, native publication, display review and browser evidence. The report retains full late-operation helper sources and payloads; it distinguishes reused roots and overlapping operation timings from new sampling and isolated throughput.

The [matched twelve-family comparison](figures/gallery-v4-nested16-comparison.jpg) and adjacent provenance JSON bind all24 method previews to full verification.

## Research delivery

The final download is `deliverables/gallery-v4-nested16-research.zip`. It contains source, five selected/ancestor adapters and training logs, the141 frozen evidence files,24run manifests, public display metadata, figure, browser report and post-freeze observations. The final performance report embeds the late native publication, display review, operation sources and complete supporting payloads. Generated scientific pixels/latents, original training images/source Parquet, base weights, optimizer/RNG checkpoints and hosting archives remain external. Extracted checks establish reproduction inputs and the planned tree, not omitted pixel integrity or guaranteed bitwise regeneration.

Before final delivery notes, the candidate package passed an independent37.57-second audit:311safe regular members, complete self-manifest coverage, CRC and all310payload hashes. A stdlib-only parent gate validated the65 recipe-pinned tested sources before importing archive code, with no unbound importable payloads. A fresh extracted child verified141 frozen inputs, five finite adapters and18,300finite/unskipped updates, plus all24run identities and the72node/18,432tile tree. Candidate audit: `runs/gallery-v4-nested16/bundle-independent-candidate-01.json`, SHA256 `6444658548efde296374e568670fe1d08f5ed8b156a818ce9e120566cf943325`.

Final ZIP delivery requires rebuilding with these notes and passing the same independent audit. Its post-build receipt is `runs/gallery-v4-nested16/bundle-independent-audit.json`, outside the ZIP; the receipt binds the exact final archive SHA256 without creating a circular embedded hash. Previous releases, the candidate package and its audit remain preserved. Owned GPU, monitor and preview-server processes have stopped cleanly.
