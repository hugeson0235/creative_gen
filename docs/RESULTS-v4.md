# Nested16 gallery results

This update implements the user's request for16×16 subimages and double-click fit/entry. The new gallery is being prepared; actual generation, final publication and ZIP validation are not yet complete. Earlier v3 artifacts and delivery remain preserved.

## Fixed controls and coverage

The selected adapter is unchanged: `models/pokemon-v3-foreground/pytorch_lora_weights.safetensors`, SHA256 `6321e900d4b5900c56af693d911cc68f8fd0e4aef64e6664d99238d0b7be6eaa`. It has18,300 cumulative optimizer updates, including12,000 added in v3; this update adds no training.

Both methods use DDIM30, re-noising strength0.95 (28 retained timesteps), CFG7.5, native512-pixel tiles and UNet batches of four. Guided sampling retains image-gradient weight0.5 over the first15 retained steps, the Rec709-weighted decoded-channel proxy and geometric foreground protection0.9. Bootstrap applies no image-gradient guidance.

The planned matrix retains twelve evolution lines and both methods:24 runs,72 nodes and18,432 tiles. Every root and child has a16×16 grid and8192×8192 logical dimensions. Two selected root tiles, (2,6) and (12,3), expand; sparse recursion and the three-node limit remain.

## Verified root reuse

Changing child geometry changes the release/run identity. The new explicit import API verifies complete donor runs, proves equivalent root sampling inputs, reconstructs recipient identities from actual anchors/crops/prompts/seeds and copies root tile PNG/PT bytes unchanged. It copies no old8×8 child outputs. The destination manifest remains incomplete with empty generation metrics until ordinary generation runs.

The actual donor inventory binds all6,144 reusable root tiles,18,528 root files and6,022,130,604 bytes. All six inference source file hashes match the donor QA snapshot. All24 imports completed, and an independent checkpoint verified all12,288 root PNG/PT files for6,144 tiles against their frozen donor bytes. The new sampling count is12,288 child tiles; reused and newly sampled outputs are reported separately. Final preservation checks will repeat after generation. Normal generation can rewrite a node's torch archive serialization while preserving its logical anchor hash; tile PNG/PT preservation is checked independently.

Focused synthetic tests exercise both methods, normal resume into16×16 children, exact root bytes and shared targets, changed-input/corruption rejection, no-clobber publication and shared-cache failure safety. Final consolidated source verification passed231 Python tests and30 viewer tests, and binds65 tested source files. The frozen source-verification report is recipe evidence.

## Double-click interaction

Expandable tile: enter and automatically fit its child. Leaf tile: fit that tile. Empty canvas: fit the whole mosaic and clear selection. Keyboard navigation, buttons, pan/pinch, palette and bounded detail loading remain.

Actual browser testing reproduced a pending-layout error: selection grew the canvas from541 to548 CSS pixels before ResizeObserver ran, causing a3.5-pixel fit-center error. The fix measures current dimensions before fitting. A native click-sequence latch also rejects first-press drag followed by a clean second press; rejected gestures retain selection. The fixed source passed30 renderer tests,9 browser-helper tests and all24 navigation pairs on the existing v3 gallery, including real trusted drag and held-preview loading checks. Final browser QA on the newly generated16×16 children is still required.

## Display export planning

The existing service has an actual256MiB archive limit. A measured96-image codec study plus all72 existing previews/targets supports native512AVIF quality30,1024-pixel previews at quality50 and512-pixel display targets at quality60, speed6/RGB/4:2:0/full range. Minified browser metadata retains coordinates, image/child links and original/display image hashes; full scientific metadata stays in generation artifacts and research evidence.

The conservative planning projection is239,546,690 bytes raw and258,701,968 bytes including a USTAR overhead estimate. These are projections from existing images, including old8×8 child samples; they do not prove that the new gallery fits. Full final output/archive measurement and representative visual comparison are required. Quality25 is an explicit fallback if actual sizes exceed the budget. AVIF softens fine background texture, and does not repair existing anatomy, stage, color or plain/washed-background errors. Original PNGs and latents remain untouched.

## Delivery status

The same Site identity is retained. Its current audience was public at policyrevision2 when this update started; publication will preserve that audience. The new recipe is frozen at canonical SHA256 `5459ae91413055edd777592a363dc7e9ed8d03f99ff3657fa9524676a48c9bfd`, with141 metadata bindings. Source QA and all root imports are complete. Siteversion5 already publishes the reviewed double-click controls on earlier v3 pixels. New child generation, final web export/publication, matched figure, performance evidence and a separately audited research ZIP remain in progress.

The actual Charizard pair finished successfully before the remaining serial queue started. Each method resumed 256 root tiles, sampled 512 new child tiles and recomputed zero cached tiles. Full subset verification passed for six nodes and 1,536 tiles. A separate acceptance check compared all 1,024 root PNG/PT files with the actual donors after generation. Recorded generation/write/export time was 417.43 seconds for bootstrap and 1,440.05 seconds for guided; model loading is excluded from these per-run times. The retained first-pair process took 1,922.56 seconds, including loading and verification. CPU work overlapped, so these are actual operation timings rather than isolated throughput measurements.

Actual visual review covered both methods' three targets/previews at 256 and 512 pixels and all 16 selected native samples individually. Guided preserves a more coherent Charizard silhouette and red Charmeleon/cream-belly structure in the children. Bootstrap remains a weak macro baseline dominated by repeated small figures and scene bands. Oversized or detached flames, duplicated tails, simplified limbs, incorrect colors, floating feet and nearly blank or washed-out backgrounds remain. Structural integrity is a separate finding from these qualitative model failures. This first-pair review does not certify the unfinished gallery.
