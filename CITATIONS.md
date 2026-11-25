# Sources

## Research

- Lars Doyle and David Mould. **Diffusion-based Image Mosaics.** Graphics Interface 2026. [DOI: 10.1145/3831423.3831442](https://doi.org/10.1145/3831423.3831442). Inspires the coarse-to-fine layout/color guidance; the implementation does not reproduce the complete superpixel/quantile method.
- Jaeyoung Chung, Hyunjin Son, Kyoung Mu Lee. **Generative Phomosaic with Structure-Aligned and Personalized Diffusion.** 2026. [arXiv:2604.06989](https://arxiv.org/abs/2604.06989). Inspires low-frequency structure guidance and personalized tile generation.
- Koorosh Roohi, Javad Rajabi, Andrew Fleet, Babak Taati. **PhotoQuilt: Training-Free Arbitrary-Resolution Photomosaics via Bootstrapped Tiled Denoising.** 2026. [arXiv:2606.30968](https://arxiv.org/abs/2606.30968), attached v2 dated November 16, 2026. Inspires shared latent initialization and independent tile denoising; SD2/DDIM and sparse recursion here are adaptations.

## Models, code and data

- [Stable Diffusion 2 base mirror](https://huggingface.co/Manojb/stable-diffusion-2-base), pinned revision `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0`; checkpoint includes its original UNet, VAE, tokenizer, and text encoder. Follow its model card/license when using or distributing derived weights.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers/tree/v0.35.1), version 0.35.1, Apache-2.0. LoRA setup and DDPM objective follow the [official text-to-image LoRA example](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py); no full example script is vendored.
- [PEFT](https://github.com/huggingface/peft), [Transformers](https://github.com/huggingface/transformers), [PyTorch](https://github.com/pytorch/pytorch), [Pillow](https://github.com/python-pillow/Pillow), and [PyArrow](https://github.com/apache/arrow); exact tested versions are recorded in `requirements.lock` and training metadata.
- [not-lain/pokemon](https://huggingface.co/datasets/not-lain/pokemon), pinned revision `412f75080a8d685d318fea706172009fbc9a7e75`, 898 species/form-labelled image/text rows. Uploader declares CC0-1.0; original artwork rights and synthetic-image history are undocumented. The provenance export preserves this distinction. Dataset Parquet SHA256: `f339388331cf3a87456519c9a99d3ae5726e5f2969ecb36b7098a098e744c785`.
- [PokéAPI](https://github.com/PokeAPI/pokeapi) and its [public API](https://pokeapi.co/api/v2/), for names, IDs, types and evolution relationships. No PokéAPI image assets are used as inference references or gallery images.
- [LoRA paper](https://arxiv.org/abs/2106.09685), for low-rank adaptation.
- [KAIST CreativeGen challenge](https://generative-models.kaist.ac.kr/creativegen/) and the supplied introduction slides, used to understand the reference requirements. This project does not certify that undocumented dataset provenance meets those requirements.

The website presents only pipeline-generated visuals. Pokémon trademarks and character rights remain with their respective owners; repository-level license labels do not independently settle those rights.
