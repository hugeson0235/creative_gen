# Pokémon quality and gallery expansion

Authorization: the user requested more fine-tuning, sensible generated-image backgrounds, and more examples; they clarified the website colors should stay unchanged. This extends the approved architecture and leaves its original release intact.

Use the same pinned SD2 base. Preserve the600-step baseline and gallery-v1. Prepare18species across the original starters plus Alakazam, Gengar and Dragonite, using three pinned transparent depiction families each. Composite each onto the same six captioned plain backgrounds without changing foreground colors. Report54source depictions and324background variants separately; source artwork permissions remain unresolved.

Warm-start rank8 LoRA from our600-step adapter with a fresh optimizer, LR5e-5 and3900additional updates. Save300-step checkpoints. Compare fixed prompt/seed panels for baseline and cumulative1500/3000/4500steps; select on actual subject and background quality, not training loss alone. No reference image or extra learned model enters inference.

Add an explicit versioned prompt profile with canonical features and contrasting neutral backgrounds. Hash resolved positive and negative prompts into generation and target-cache identities; preserve legacy recipe hashes. Publish six evolved roots under both methods, with8×8outer/4×4child grids and two selective descendants. Profile optional one-bootstrap/one-guided concurrency against20GiB before using it.

A central recipes/gallery-v2.json binds adapter/hash, catalog/hash, prompts, species/methods, seeds and generation settings. Its orchestration verifies every run and shared target, stages only generated visuals, builds comparison evidence, and packages the new model/reproduction files. Keep the existing UI colors and reuse the private Site identity and audience.

- [x] Prepare and visually inspect alpha-preserving data and palette variants.
- [ ] Test warm-start identity, strict resume and class balancing; run actual fine-tuning.
- [ ] Compare checkpoint samples and select the adapter.
- [ ] Test explicit prompt/cache identities and release integrity.
- [ ] Render and inspect twelve mosaics, verify artifacts, and stage the gallery.
- [ ] Run complete Python/Node and browser coverage; review changes.
- [ ] Publish updated private Site and deliver new model/results/bundle.

Preparation evidence: `data/pokemon-v2/provenance.json`, metadata SHA256 `63b5b24a4fc2d56e95bfb6d78c80bf5a9298a4e6c5b8b358ce62bbcf4b7146d9`, and `runs/data-v2/contact-sheet.jpg`. Baseline fixed-prompt samples are complete in `runs/panels-v2/baseline-600`; they expose stage/anatomy errors and inconsistent backgrounds, so prompt wording alone is insufficient. The actual additional3900-step run has started. Initial CPU suite:88 tests; viewer:12 tests; legacy browser flow passed all six existing entries. Fresh review is tightening negative conditioning cache and served-release evidence before the new gallery is rendered.
