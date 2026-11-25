"""Train our own species-conditioned LoRA on the approved SD2 base.

The adapter setup and DDPM training objective follow Hugging Face Diffusers'
Apache-2.0 text-to-image LoRA example (v0.35.1). Training images never enter
the inference/export pipeline. This small trainer caches frozen encodings so
the singleton-per-species pilot does not repeatedly run the VAE/text encoder.
"""

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 600
    rank: int = 8
    learning_rate: float = 1e-4
    resolution: int = 512
    accumulation: int = 1
    seed: int = 2026
    checkpoint_every: int = 100

    def validate(self):
        for name in ["steps", "rank", "accumulation", "checkpoint_every"]:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.resolution, int) or self.resolution < 64 or self.resolution % 8:
            raise ValueError("resolution must be at least 64 and divisible by eight")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.1:
            raise ValueError("learning_rate must be finite and in (0, 0.1]")


def training_identity(config: TrainingConfig, metadata: Path) -> str:
    config.validate()
    value = {"config": asdict(config), "metadata_sha256": file_sha256(metadata), "model": MODEL_ID, "revision": MODEL_REVISION}
    records = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    if any("file_name" in row for row in records):
        rows = load_training_rows(metadata)
        # Prepared datasets already bind image bytes through their validated
        # prepared_sha256 fields inside the metadata hash. Local manifests
        # without those fields need an explicit image-hash identity component.
        if any(not row.get("prepared_sha256") for row in rows):
            value["image_sha256"] = [row["verified_sha256"] for row in rows]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_training_rows(metadata: Path) -> list[dict]:
    metadata = Path(metadata).resolve()
    rows = []
    for line in metadata.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image = (metadata.parent / row["file_name"]).resolve()
        if not image.is_relative_to(metadata.parent) or not image.is_file():
            raise ValueError(f"Invalid training image path: {row['file_name']}")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Training image must have a nonempty text caption")
        actual_hash = file_sha256(image)
        if row.get("prepared_sha256") and row["prepared_sha256"] != actual_hash:
            raise ValueError(f"Prepared image hash mismatch: {row['file_name']}")
        rows.append({**row, "image_path": str(image), "verified_sha256": actual_hash})
    if not rows:
        raise ValueError("Training dataset is empty")
    return rows


def validate_adapter_update(delta: float, *, completed_before: int, requested_steps: int):
    if not math.isfinite(delta) or delta < 0:
        raise RuntimeError("Adapter weights contain an invalid change")
    if delta == 0 and completed_before < requested_steps:
        raise RuntimeError("Training did not change the adapter weights")


def train(data: Path, output: Path, config: TrainingConfig, resume: Path | None = None) -> dict:
    config.validate()
    metadata = Path(data) / "metadata.jsonl"
    rows = load_training_rows(metadata)
    identity = training_identity(config, metadata)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training.json").exists() and resume is None:
        raise ValueError("Output already contains a training run; use a new directory or --resume")

    import importlib.metadata
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for actual LoRA training")
    device = torch.device("cuda")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    rng = random.Random(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    start_time = time.monotonic()
    common = {"revision": MODEL_REVISION, "variant": "fp16", "torch_dtype": torch.float16}
    print("Loading exact approved SD2 components", flush=True)
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", **common).to(device)
    encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", **common).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer", revision=MODEL_REVISION)
    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler", revision=MODEL_REVISION)
    vae.requires_grad_(False).eval()
    encoder.requires_grad_(False).eval()
    cached = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            with Image.open(row["image_path"]) as source:
                rgba = ImageOps.exif_transpose(source).convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
                image = ImageOps.fit(image, (config.resolution, config.resolution), method=Image.Resampling.LANCZOS)
            tokens = tokenizer(row["text"], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device)
            embedding = encoder(tokens)[0].cpu()
            for flipped in [False, True]:
                augmented = ImageOps.mirror(image) if flipped else image
                pixels = torch.from_numpy(np.array(augmented, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float16)
                latent = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                cached.append((latent.cpu(), embedding))
            print(f"Cached {index + 1}/{len(rows)}: {row.get('species', row['text'])}", flush=True)
    del vae, encoder
    torch.cuda.empty_cache()
    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", **common).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=config.rank, lora_alpha=config.rank, init_lora_weights="gaussian", target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    trainable = [p for p in unet.parameters() if p.requires_grad]
    for parameter in trainable:
        parameter.data = parameter.data.float()
    unet.enable_gradient_checkpointing()
    unet.train()
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    first_step = 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume checkpoint does not match model, dataset, and training configuration")
        set_peft_model_state_dict(unet, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rng.setstate(state["python_rng"])
        first_step = state["step"]
        if not isinstance(first_step, int) or not 0 <= first_step <= config.steps:
            raise ValueError("Resume checkpoint step is outside the requested training run")
    initial = {key: value.detach().float().cpu().clone() for key, value in get_peft_model_state_dict(unet).items()}
    record = {
        "schema_version": 1, "status": "training", "identity": identity,
        "model": MODEL_ID, "revision": MODEL_REVISION, "config": asdict(config),
        "dataset_metadata_sha256": file_sha256(metadata),
        "verified_training_image_sha256": [row["verified_sha256"] for row in rows],
        "dataset_provenance_sha256": file_sha256(Path(data) / "provenance.json") if (Path(data) / "provenance.json").exists() else None,
        "training_images": len(rows), "cached_variants": len(cached),
        "species": sorted({row.get("species", "unknown") for row in rows}),
        "independent_validation": "Not available for singleton species; flips are training augmentation, not a holdout.",
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]},
        "precision": "fp16 frozen weights/autocast; fp32 LoRA and optimizer; GradScaler",
        "attention_backend": "PyTorch scaled_dot_product_attention (Diffusers default)",
        "training_reference": "https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py",
    }
    atomic_json(output / "training.json", record)

    def save(step: int, destination: Path, include_state: bool):
        destination.mkdir(parents=True, exist_ok=True)
        adapter = get_peft_model_state_dict(unet)
        StableDiffusionPipeline.save_lora_weights(destination, unet_lora_layers=convert_state_dict_to_diffusers(adapter), safe_serialization=True)
        if include_state:
            state = {"identity": identity, "step": step, "adapter": {k: v.cpu() for k, v in adapter.items()}, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "python_rng": rng.getstate()}
            temporary = destination / "state.tmp"
            torch.save(state, temporary)
            temporary.replace(destination / "state.pt")

    print(f"Training {len(trainable)} adapter tensors / {record['trainable_parameters']:,} parameters for {config.steps} steps", flush=True)
    with (output / "loss.jsonl").open("a" if resume else "w", buffering=1) as log:
        for step in range(first_step + 1, config.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0.0
            for _ in range(config.accumulation):
                clean, embedding = cached[rng.randrange(len(cached))]
                clean = clean.to(device)
                embedding = embedding.to(device)
                noise = torch.randn_like(clean)
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (clean.shape[0],), device=device).long()
                noisy = scheduler.add_noise(clean, noise, timesteps)
                target = scheduler.get_velocity(clean, noise, timesteps) if scheduler.config.prediction_type == "v_prediction" else noise
                if scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
                    raise ValueError(f"Unsupported training prediction type {scheduler.config.prediction_type}")
                with torch.autocast("cuda", dtype=torch.float16):
                    prediction = unet(noisy, timesteps, encoder_hidden_states=embedding).sample
                    loss = F.mse_loss(prediction.float(), target.float()) / config.accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                scaler.scale(loss).backward()
                accumulated += float(loss.detach())
            scaler.unscale_(optimizer)
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            result = {"step": step, "loss": accumulated, "gradient_norm": gradient_norm if math.isfinite(gradient_norm) else None, "optimizer_step_skipped": scaler.get_scale() < old_scale, "elapsed_seconds": time.monotonic() - start_time, "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            log.write(json.dumps(result, allow_nan=False) + "\n")
            if step == 1 or step % 25 == 0 or step == config.steps:
                print(json.dumps(result), flush=True)
            if step % config.checkpoint_every == 0:
                save(step, output / f"checkpoint-{step:05d}", include_state=True)
    save(config.steps, output, include_state=False)
    changed = sum(float((value.detach().float().cpu() - initial[key]).square().sum()) for key, value in get_peft_model_state_dict(unet).items())
    validate_adapter_update(changed, completed_before=first_step, requested_steps=config.steps)
    record.update(status="complete", completed_steps=config.steps, continued_from_step=first_step, elapsed_seconds=time.monotonic() - start_time, peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(), adapter_delta_squared_norm=changed, adapter_sha256=file_sha256(output / "pytorch_lora_weights.safetensors"))
    atomic_json(output / "training.json", record)
    print(json.dumps({"output": str(output), "adapter_sha256": record["adapter_sha256"], "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = TrainingConfig(steps=args.steps, rank=args.rank, learning_rate=args.learning_rate, resolution=args.resolution, accumulation=args.accumulation, seed=args.seed, checkpoint_every=args.checkpoint_every)
    train(args.data, args.output, config, args.resume)


if __name__ == "__main__":
    main()
