# Pokémon quality and gallery expansion

Authorization: the user requested more fine-tuning, sensible generated-image backgrounds, and more examples. They clarified that background changes apply to generated images only. This extends the approved architecture and preserves the original release.

Use the same pinned SD2 base and preserve the 600-step adapter and gallery-v1. Prepare 18 species across the original starters plus Alakazam, Gengar and Dragonite, using three pinned transparent depiction families each. Composite each onto the same six captioned plain backgrounds without changing foreground colors. Report 54 source depictions and 324 background variants separately.

Warm-start rank-8 LoRA from our 600-step adapter with a fresh optimizer, LR 5e-5 and 3,900 additional updates. Save 300-step checkpoints and compare fixed prompt/seed panels. A bounded second continuation adds 1,800 updates at LR 1e-4, seed 2027, for 6,300 cumulative updates. No reference image or extra learned model enters inference.

Publish six evolved roots under both methods, with 8×8 outer and 4×4 child grids and two selective descendants. A central recipe binds adapters, full training ancestry, data, literal prompts, seeds, settings and immutable selection evidence. Profile one-bootstrap/one-guided concurrency against 20 GiB before using it. Reuse the private Site identity and audience.

- [x] Prepare and visually inspect alpha-preserving data and palette variants.
- [x] Test strict continuation/resume and class balancing; complete actual fine-tuning.
- [x] Compare checkpoints, choose the 6,300-update adapter and recorded text-only target seeds.
- [x] Test prompt/cache identity, cumulative training ancestry and release integrity (106 Python / 12 Node tests).
- [x] Render and inspect twelve mosaics, verify all artifacts, and stage the gallery.
- [x] Run complete browser coverage and fresh final review (all 12 pairs, no page errors; 106 Python / 12 Node tests pass).
- [x] Publish the updated private Site and deliver model/results/bundle.

Preparation evidence: `data/pokemon-v2/provenance.json`, metadata SHA256 `63b5b24a4fc2d56e95bfb6d78c80bf5a9298a4e6c5b8b358ce62bbcf4b7146d9`, and `runs/data-v2/contact-sheet.jpg`. There are 54 unique source depictions, 324 background composites and 648 cached flip variants. These are not independent held-out views; underlying artwork clearance remains unverified.

Training completed: 3,900 additional updates in 1,420.55 seconds, then 1,800 additional updates in 703.79 seconds. The selected adapter SHA256 is `88076357e2f3f8b257193fa332fe6ea0f166e97eda4d6a85749c206731759862`. On the fixed 12-prompt panel, mean border color MAE declined from 0.315655 to 0.166391 (47.3%). This measures background consistency, not species recognition.

Ruling: select the completed 6,300-update adapter and use recorded qualitative seed curation, including an explicit vector-style Blastoise prompt. It has the lowest fixed-panel background error and clearer stage features, though colors and anatomy remain imperfect. Curation does not establish unselected recognition accuracy.

Ruling: use strength 0.85 for both methods after the paired 32-tile native-512 pilot. Charmeleon and Haunter outlines are clearer than at 0.65; crop matching weakens. Combined crop MSE64 at 0.85 is 0.043065 bootstrap / 0.024672 guided, versus 0.029247 / 0.016253 at 0.65. Guidance preserves more target color at both settings. Wrong colors, cropped figures, misplaced flames and inconsistent detached hands remain possible.

All decisions above are recorded in immutable `models/pokemon-v2-selected/selection.json` and `runs/pilot-v2/pilot.json`, bound by `recipes/gallery-v2.json`. Fresh source suite: 106 Python tests and 12 viewer tests passed. Optional concurrency profiling and final rendering follow.

Concurrency profile complete: one bootstrap and one guided worker generated four native 512px tiles each at strength 0.85. Total-device nvidia-smi peak 15,578 / 20,480 MiB, sampled every approximately 0.2 seconds (longest interval 0.423s), leaving 4,902 MiB. Both workers completed, shared target hash agreed, and the GPU returned idle. Use the measured two-lane option for the full release. Evidence: `runs/concurrency-v2/summary.json`.

Final fresh code audit: no actionable correctness or requirements findings. Actual training logs verify all 600 + 3,900 + 1,800 unique sequential updates and zero skipped updates; all curated prompts/seeds match selected-adapter sample records. Rendered-artifact and publication checks remain pending.

Final rendering complete: all 12 recipes / 36 nodes / 1,152 native512 tiles pass full artifact verification. Six-root visual review covers36 previews and57 native samples; all24 exact child target checks pass. One unspecified CUDA launch failure was isolated and recovered with unchanged recipe; Alakazam resumed four valid saved tiles. The concurrent-phase memory monitor ended at that interruption, so its15,734MiB sampled peak is not full resumed-phase coverage. Fresh106 Python /12 Node checks and all12 browser pair flows passed with zero page errors.

Private Site version2 published successfully from webcommit52402b6560764412c9920b04ce0e5beef979ea1d. A64MiB per-push limit required an undeployed intermediate source transfer; final source tree matches the tested tree exactly. Research ZIP validation passed: 136 files, 21,306,970 bytes, CRC/payload hashes/safe extracted release all pass; SHA256 `3b5332b76dc670f97fec889c2bd8689235383ff7f163be15ee74761e7c171522`. Original baseline ZIP hash remains unchanged. All requested work is complete; keep the existing feature branch and workspace because this repository has no integration base or remote.
