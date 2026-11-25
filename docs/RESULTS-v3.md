# V3 results

The contextual continuation completed **6,000 additional optimizer updates**, bringing its lineage to **12,300 cumulative updates**. Gallery selection and final rendering are still in progress; the completed measurements below describe training, not a completed gallery or a species-recognition score.

## Training and data

The base remains `Manojb/stable-diffusion-2-base` at revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`. Its rank-8 UNet adapter contains **1,659,904 trainable parameters**. Original UNet weights, CLIP text encoder and VAE remain frozen. The new stage uses native512 images, learning rate 0.00005, accumulation 1, seed 2028 and a normalized native-alpha-weighted denoising MSE with foreground/background weights 2:1. A foreground mask receives exactly the same horizontal flip as its image and is area-downsampled to latent resolution.

The dataset has **108 distinct source depictions**, **36 species**, six pinned landscape photographs and **1,296 photographic composites** with aligned alpha masks. The cached horizontal flips produce 2,592 variants. Three source depictions per species are reused across scenes and subject sizes; these are augmentations, not additional independent depictions or a validation holdout. [DATA-v3](DATA-v3.md) records exact URLs, byte hashes, captured license evidence, caption lengths and preparation commands. Original opaque character colors are preserved during compositing. Training inputs include imperfect contact/lighting; the composites are not real Pokémon photographs.

The initialization is the actual 6,300-update adapter (`pokemon-v2-selected`, byte-identical to `pokemon-v2-extra`), following earlier 600 + 3,900 + 1,800 stages. The completed new record has identity `e01df89e748372e0b2e960b29660d38f4fe30b1477da65d26ed1e47284a9db1e`. Final weights: `models/pokemon-v3/pytorch_lora_weights.safetensors`, SHA256 `eab2a2fee700243f9836250a8b484c3c764b97918c1520f669d3ed3c1f751872`.

The CPU audit independently verified all 6,000 consecutive loss records, finite losses and gradient norms, **zero skipped optimizer updates**, all 256 finite and updated adapter tensors, all six 1,000-step checkpoints, matching final/checkpoint 6000 tensors, recomputed training identity, actual image/mask bytes and full parent lineage. The adapter's squared update norm is 76.3386501558125. These checks establish that training ran and changed the weights; they do not establish recognition quality.

Recorded stage elapsed time is 2,312.47 seconds. It includes frozen-encoding caching, a 109.37-second controlled pause and early concurrent sampling probes, so it is not isolated optimizer throughput. Peak PyTorch allocation/reservation is 2,023,896,576 / 2,157,969,408 bytes (1.885/2.010GiB) on the 20,480 MiB GRID A100D-20C. These allocator peaks differ from total-device nvidia-smi measurements. Precision is fp16 frozen weights/autocast and fp32 LoRA/optimizer parameters; the inference VAE remains fp32.

## Methods and quality checks

Generated images request varied forest, lake shore, meadow, coast, desert or ruins scenery. The website palette is unchanged. Deterministic tile-context rules use each generated target crop and seed to choose a plausible scene prompt. No original character artwork or background photograph enters inference. The guided method attenuates gradients in a geometric central region; this is an approximation, not a learned subject mask.

Matched 36-species checkpoint panels use identical literal positive/negative prompts, seeds, native512 size, CFG 7.5 and 30 DDIM steps. Baseline 6,300, additional 1,000, 3,000 and 6,000 checkpoints are compared with hash-checked native images. Border RGB variation describes texture only; visual review separately records evolution-stage features, colors, framing and scenery. The panels are training-domain selection evidence, not an independent recognition benchmark.

Overlapping training and sampling failed twice in the original CLIP scaled-dot-product-attention path with a CUDA unspecified-launch failure. Saved adapters were finite and a fresh CUDA matrix multiply passed. An identical complete 36-image preview succeeded while training compute was temporarily paused, with the trainer's CUDA context still allocated, after which training resumed and completed. This implicates overlapping compute; the driver/kernel cause remains unresolved. Evaluation and generation use one compute owner. Full failure/control evidence is retained in `runs/panels-v3/cuda-diagnosis.json`.

Final checkpoint/root selection, the selected-root 16-grid tile pilot, actual batching profiles, gallery measurements, visual review, browser QA and publication will be recorded here after completion. Earlier releases and their archives remain intact.

The completed foreground2 panels were independently rejected for final-gallery selection. Scenery became much richer, but Charizard lost wings or placed fire on its hands, Gloom confused other blue species, and Poliwrath often acquired a turtle shell. A further bounded6,000-update stage is now running from the completed12,300 model, using the unchanged data, foreground weight12, learning rate0.00005 and seed2029. Its preflight identity is `21908df904ed5ea0423e27b20a277716b731e320cc5db20b094c42d35b7902bc`; planned cumulative count18,300. This remains an ongoing experiment until its actual panels are assessed.
