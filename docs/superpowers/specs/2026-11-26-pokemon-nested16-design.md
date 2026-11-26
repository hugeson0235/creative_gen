# 16×16 nested mosaics and double-click navigation

The user requests 16×16 subimages as well as roots, and double-click image fit/entry. This extends the approved Pokémon photomosaic architecture; both existing methods and all twelve evolution lines remain available.

Every generated mosaic node uses 16×16 native 512-pixel tiles (8192×8192). Sparse recursion still expands two root tiles, retaining three nodes per run: 24 runs, 72 nodes, 18,432 tiles. Keep the selected adapter, prompts, seeds, batch size four, DDIM30/strength0.95, guided weight0.5/first15 steps, lightness objective and protection0.9. No further training is requested.

## Approaches and implementation decisions

Full regeneration would require about nine GPU hours based on earlier timings. Explicit verified root reuse leaves 12,288 new child tiles, about six GPU hours, while preserving the actual selected root/parent outputs. Choose verified reuse in a separate release and output tree. Never claim imported tiles were freshly generated or reuse old 8×8 child crops. Verify complete donors, prove all effective root sampling inputs identical, derive recipient identities, preserve PNG/PT bytes and record donor provenance. Normal generation must resume 256 imported root tiles and generate 512 child tiles per run. Old releases and artifacts stay intact.

Double-clicking an expandable tile opens and fits its child. Double-clicking a leaf fits that tile in the viewport; background fits the whole mosaic. The leaf behavior is the implementer's proposed default, presented to the user in an optional clarification. Preserve pointer pan/pinch, loading/race protection, buttons and keyboard navigation. Use the clicked coordinate rather than a stale selection, and suppress drag/gesture double-clicks. Retain palette and layout.

The current Site is public at access policy revision2; preserve its audience and identity. The expanded gallery exceeds the measured256MiB archive limit at the previous web encoding. Calibrate web-only AVIF quality/resolution against real samples and actual final sizes, retain native scientific PNG/PT files, and document any loss of display detail. A Worker/R2 migration is an alternative if a usable static display encoding cannot fit; do not assume it is necessary or reduce example coverage.

## Acceptance

- Every root and child has grid16,256 tiles and8192-square logical dimensions; selected child anchors and parent pixels remain exact.
- Both methods retain the stated re-noising/guidance controls and twelve lines.
- Focused reuse tests reject changed sampling inputs/corrupt donors/unsafe destinations and prove root preservation plus new child generation.
- Renderer and actual browser checks exercise double-click child entry, leaf fit, whole-mosaic fit and loading/drag/stale-selection behavior.
- Full artifact verification, visual checks of newly generated children, all24 browser pairs and exact pushed-source/native publication succeed before reporting completion.
- Deliver a new versioned research ZIP with honest reuse/fresh metrics and independently audited payload/source/lineage inputs; keep earlier ZIPs unchanged.
