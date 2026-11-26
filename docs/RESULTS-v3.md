# V3 results

The selected adapter completed **18,300 cumulative optimizer updates**, including **12,000 additional updates since v2**. Training, model/root selection, the selected-root tile pilot and two actual GPU profiling processes are complete. The v3 release recipe is frozen; **gallery rendering, final asset/browser QA, publication and the research bundle remain pending**. The counts below distinguish completed experiments from the planned gallery.

## Training and data

The base is `Manojb/stable-diffusion-2-base` at revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`. A rank-8 UNet adapter has **1,659,904 trainable parameters**; original UNet weights, CLIP text encoder and VAE remain frozen. Both new stages use native 512-pixel images, learning rate 0.00005, accumulation 1, and a checkpoint every 1,000 updates. The normalized native-alpha-weighted denoising loss applies the same horizontal flip to image and mask, then area-downsamples the mask to latent resolution.

| Completed stage | Initialization | Additional updates | Foreground/background weight | Seed | Cumulative updates | Recorded elapsed time |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `models/pokemon-v3` | Actual v2 6,300-update adapter | 6,000 | 2:1 | 2028 | 12,300 | 2,312.47 s |
| `models/pokemon-v3-foreground` | Completed `pokemon-v3` | 6,000 | 12:1 | 2029 | 18,300 | 2,169.31 s |

The first initialization used `pokemon-v2-selected`, whose weights are byte-identical to `pokemon-v2-extra`. Earlier stages contributed 600 + 3,900 + 1,800 updates. The final selected weights are `models/pokemon-v3-foreground/pytorch_lora_weights.safetensors`, SHA256 `6321e900d4b5900c56af693d911cc68f8fd0e4aef64e6664d99238d0b7be6eaa`. The final training identity is `21908df904ed5ea0423e27b20a277716b731e320cc5db20b094c42d35b7902bc`; [model selection](../models/pokemon-v3-foreground/selection.json) records its rationale and limitations.

The actual dataset contains **36 species, 108 distinct original depictions, six pinned landscape photographs and 1,296 composites with aligned alpha masks**. Cached horizontal flips produce 2,592 variants. The same three depictions per species are reused across scenes and two subject sizes; these are augmentations, not independent examples or a validation holdout. [DATA-v3](DATA-v3.md) records exact sources, licenses, byte hashes and preparation commands. Opaque foreground colors are preserved during compositing. The pinned tokenizer audit found a maximum of 52 tokens within the 77-token limit, with no truncated captions. Contact shadows and lighting are imperfect, and the composites are not real Pokémon photographs. Underlying Pokémon artwork clearance remains unverified separately from the recorded source licenses.

The [first-stage audit](../runs/data-v3/training-audit.json) and [foreground-stage audit](../runs/data-v3/foreground-training-audit.json) each verify 6,000 consecutive loss records, finite losses and gradient norms, **zero skipped optimizer updates**, all 256 finite and updated adapter tensors, all six checkpoints, matching final/checkpoint-6000 tensors, actual image/mask bytes and recomputed training identities. The respective squared adapter update norms are 76.33865 and 32.80319. These checks establish that training ran and changed the weights; they do not establish recognition quality.

Elapsed times are training-record wall times, including loading, caching, optimizer work and checkpoint writes. The first stage also includes a controlled pause and failed overlapping inference probes; those effects are not attributed to the separate second stage. Neither time is isolated optimizer throughput. Both records report peak PyTorch allocation/reservation of 2,023,896,576 / 2,157,969,408 bytes (1.885 / 2.010 GiB) on the 20,480 MiB GRID A100D-20C. Precision is fp16 frozen weights/autocast with fp32 LoRA and optimizer parameters; the inference VAE remains fp32. Allocator peaks differ from total-device memory use.

## Checkpoint and root selection

Six matched 36-species panels cover the 6,300-update baseline, the first continuation at +1,000/+3,000/+6,000, and the foreground-12 continuation at +3,000/+6,000. All use the same literal positive/negative prompts, seeds, native 512-pixel size, CFG 7.5 and 30 DDIM steps. The two foreground-12 panels received a full **72-image native review**, compared with the earlier controls. Reviews bind actual image/adapter hashes and separately describe diagnostic stage features, colors, framing and scenery. Border texture metrics describe variation, not species correctness.

The first continuation improved scenery but retained substantial stage confusion. The [final comparison](../runs/panels-v3/foreground-final-recommendation.json) selects the foreground-12 +6,000 checkpoint as the stronger **usable prototype**: gains include a clearer Bulbasaur bulb, Venusaur flower/trunk, red Charmeleon, dark Gastly core, Butterfree eyes/wing panels, Kakuna shell, Vileplume blue body and Poliwrath spiral/gloves. It also records opposing regressions, including absent fixed-seed Blastoise cannons and poorer Oddish anatomy. Missing buds, misplaced fire, extra eyes/limbs and confused plant/insect stages persist. The second stage changes the seed and adds updates as well as increasing the foreground weight, so these comparisons do not isolate the weight's causal effect.

Both completed v3 stages also have a 96-candidate root panel. The **final 96 candidates** span 12 roots × two plausible scenes × four seeds. Two reviewers covered all final candidates, and one choice per family was recorded in [root selection](../runs/gallery-v3/root-selection.json), with exact prompts, seeds, image/latent hashes and remaining defects. The [12 literal prompt plans](../runs/gallery-v3/curated-prompt-plans.json) retain the corresponding predecessor stages. These are curated training-domain examples, not an independent holdout, an unbiased recognition benchmark or a claim of canonical-perfect anatomy.

## Selected-root tile pilot

The completed [pilot](../runs/pilot-v3/foreground-selected/pilot.json) generated **80 native 512-pixel predecessor tiles** from actual 16×16 crops of curated Charizard (desert, seed 3033) and Poliwrath (lake, seed 3031) targets. It covers four coordinates per root, strengths 0.85/0.95/1.0, guided weights 0.15/0.5, and a protection-0 comparison at strength 1.0/weight 0.15. The [native-image review](../runs/pilot-v3/foreground-selected/visual-review.json) verifies all 80 image hashes and eight raw crop hashes.

The selected common controls are **strength 0.95, guided weight 0.15 and geometric foreground protection 0.9**. Strength 0.85 sometimes preserves blue rather than red Charmeleon skin or malformed double frog spirals; 1.0 often shifts to an orange seated lizard. Weight 0.5 can improve isolated frog details but also produces yellow scenery washes and bubble/ring artifacts. Weight 0.15 is the better cross-crop compromise. Protection 0 versus 0.9 gives small mixed effects at the tested maximum strength, rather than proving a universal benefit at 0.95. Bootstrap does not apply pixel guidance.

Main bodies fit within the inspected frames, but oversized flame/aura effects can extend beyond the edges. Extra fire, eyes, limbs, tail rings and floating frog figures remain. This is a two-family, four-coordinate pilot using singleton tile sampling; full batched gallery QA is still required.

## GPU batching and repeatability

Two completed processes profiled the actual final adapter at the selected controls, comparing singleton sampling with fixed UNet groups of four. Each method used four Charizard-derived crops and two repeats per process. The [independent profile review](../runs/batch-profile-v3/selected-profile-review.json) checked actual inputs, native images, tensor hashes and recorded differences.

| Method | Singleton mean seconds per four tiles, across processes | Batch-4 mean seconds per four tiles | Observed speedup | Batch-4 peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: |
| Bootstrap | 5.039–5.069 | 2.192–2.194 | 2.297–2.312× | 2.890 / 3.969 GiB |
| Guided | 8.261–9.762 | 4.756–4.765 | 1.734–2.052× | 7.788 / 9.707 GiB |

Timing synchronizes sampling and serial final decode, excluding setup, file writes and full-node exports. VAE guidance and final decoding remain per item. These process-local allocator observations are not total-device memory measurements or all-gallery throughput/headroom guarantees. The profile uses the default generated Charizard target, whereas the curated pilot uses seed 3033; both are relevant but distinct probes. Batch 8 was not profiled on the selected adapter. Final settings select **batch 4**, with actual full-render quality and repair checks pending.

Bootstrap repeats exactly for a fixed batch shape in these processes, while batch 4 differs numerically from singleton. Guided sampling is **not bitwise repeatable**, including singleton repeats and fresh-process runs. Matching batch-4 repeats across processes reached a maximum latent RMS difference of 0.03547 and image RMSE of 3.109 on the 0–255 scale. Persisted valid outputs and anchors must therefore be preserved and verified during resume; these measurements do not guarantee exact regeneration.

Overlapping training and sampling previously failed twice with a CUDA unspecified-launch error in the original CLIP attention path. An identical preview succeeded while training compute was paused, and adapters remained finite. The driver/kernel cause is unresolved; [diagnosis](../runs/panels-v3/cuda-diagnosis.json) preserves the controls. Production uses one GPU compute owner.

## Root reuse and frozen gallery recipe

The [root-target reuse record](../runs/gallery-v3/root-target-reuse.json) binds actual cached pilot targets for Charizard and Poliwrath. Charizard reproduces its candidate exactly. Poliwrath has small image/latent drift despite the same prompt and seed: mean absolute RGB differences are approximately 1.08/255 per channel, with a visually nearly identical pose. Candidate hashes are selection evidence, not guaranteed future production bytes. The actual pilot latents are reused in the production target cache; other roots are cached on first generation. **Both methods share each saved target**, and subsequent verification binds actual generated bytes. Pilot cache tensors and generated pixels are excluded from the research bundle; metadata records their hashes.

[`recipes/gallery-v3.json`](../recipes/gallery-v3.json) is frozen with canonical identity `51815d994435fdff47e459133c9c38ab9556f0067eb596cb0a8db4edbc235c20` and **93 bound metadata evidence files**. Its planned matrix is **24 recipes, 72 nodes and 9,216 tiles**: 12 evolution families under both methods, each with a 16×16 root and two selected 8×8 children. Native tiles are 512 pixels, giving 8192×8192 roots and 4096×4096 children. Pyramids are disabled. Sparse recursion expands selected tiles rather than every second-level image.

Generated images request varied forest, shore, meadow, coast, desert or ruins scenery. Deterministic context rules use the generated parent crop and seed; no original character artwork or source photograph enters inference. Geometric center protection is a heuristic, not learned segmentation. **The website palette is unchanged**; the viewer bounds native-tile requests and decoded-image retention while panning and zooming.

The source QA record reports 184 passing Python tests and 20 passing viewer tests. These are unit/integration and renderer checks, separate from actual GPU and served-gallery QA. The pending work is to finish all planned renders, verify every artifact and shared anchor, inspect batched root/child tiles, record actual gallery timing/device memory, stage assets and the comparison figure, run all 24 browser pairs, publish the verified tree, and validate the research ZIP and extracted reproduction inputs. No completed v3 gallery, publication or bundle is claimed here. Earlier releases remain intact.
