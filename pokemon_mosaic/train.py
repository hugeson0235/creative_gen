"""Train our own species-conditioned LoRA on the approved SD2 base.

The adapter setup and DDPM training objective follow Hugging Face Diffusers'
Apache-2.0 text-to-image LoRA example (v0.35.1). Training images never enter
the inference/export pipeline. This small trainer caches frozen encodings so
the singleton-per-species pilot does not repeatedly run the VAE/text encoder.
"""

import argparse
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
import time
from dataclasses import InitVar, asdict, dataclass
from pathlib import Path

from .core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256

SAMPLER_VERSION = "species-balanced-v1"


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 600
    rank: int = 8
    learning_rate: float = 1e-4
    resolution: int = 512
    accumulation: int = 1
    seed: int = 2026
    checkpoint_every: int = 100
    # InitVar keeps dataclasses.asdict(default_config) identical to v1/v2.
    # Nondefault objectives are serialized explicitly by training_config_dict.
    foreground_weight: InitVar[float] = 1

    def __post_init__(self, foreground_weight):
        object.__setattr__(self, "foreground_weight", foreground_weight)

    def validate(self):
        for name in ["steps", "rank", "accumulation", "checkpoint_every"]:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.resolution, int) or self.resolution < 64 or self.resolution % 8:
            raise ValueError("resolution must be at least 64 and divisible by eight")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.1:
            raise ValueError("learning_rate must be finite and in (0, 0.1]")
        _validate_foreground_weight(self.foreground_weight)


def _validate_foreground_weight(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1:
        raise ValueError("foreground_weight must be finite and at least one")


def training_config_dict(config: TrainingConfig) -> dict:
    """Keep the legacy 1:1 configuration byte identity; bind other weights."""
    config.validate()
    result = asdict(config)
    if config.foreground_weight != 1:
        # argparse produces floats; API callers commonly pass integer 2.
        result["foreground_weight"] = float(config.foreground_weight)
    return result


def training_objective(config: TrainingConfig) -> dict:
    config.validate()
    if config.foreground_weight == 1:
        return {"name": "denoising-mse", "version": 1,
                "normalization": "mean squared error over batch, channels and pixels"}
    return {"name": "native-alpha-weighted-denoising-mse", "version": 1,
            "foreground_weight": float(config.foreground_weight), "background_weight": 1,
            "mask": "native alpha in [0,1]; identical horizontal flip; area downsample to latent resolution",
            "normalization": "sum(weight * channel_mean_squared_error) / sum(weight)"}


def training_identity(config: TrainingConfig, metadata: Path, *, init_adapter_sha256: str | None = None) -> str:
    config.validate()
    value = {"config": training_config_dict(config), "metadata_sha256": file_sha256(metadata), "model": MODEL_ID, "revision": MODEL_REVISION}
    if init_adapter_sha256 is not None:
        value["init_adapter_sha256"] = init_adapter_sha256
    records = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    species_counts = Counter(row.get("species", row.get("text", "unknown")) for row in records)
    if len(set(species_counts.values())) > 1:
        # Equal class counts have exactly the old index-sampling trajectory.
        # Unequal classes change that algorithm and must reject legacy states.
        value["sampler_version"] = SAMPLER_VERSION
    if any("file_name" in row for row in records) or config.foreground_weight != 1:
        rows = load_training_rows(metadata, foreground_weight=config.foreground_weight,
                                  resolution=config.resolution)
        # Prepared datasets already bind image bytes through their validated
        # prepared_sha256 fields inside the metadata hash. Local manifests
        # without those fields need an explicit image-hash identity component.
        if any(not row.get("prepared_sha256") for row in rows):
            value["image_sha256"] = [row["verified_sha256"] for row in rows]
        if config.foreground_weight != 1:
            value["objective"] = training_objective(config)
            value["foreground_mask_sha256"] = [row["verified_foreground_mask_sha256"] for row in rows]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class SpeciesBalancedSampler:
    """Uniform classes, then uniform cached examples/flip variants per class."""
    def __init__(self, species):
        groups = defaultdict(list)
        for index, name in enumerate(species):
            groups[name].append(index)
        if not groups:
            raise ValueError("Cannot sample an empty species cache")
        self.groups = list(groups.values())
        self.count = len(species)
        self.equal_counts = len({len(group) for group in self.groups}) == 1

    def choose(self, rng):
        # This is exactly uniform by species when counts match, and preserves
        # the original nine-class run's RNG trajectory for strict legacy resume.
        if self.equal_counts:
            return rng.randrange(self.count)
        group = self.groups[rng.randrange(len(self.groups))]
        return group[rng.randrange(len(group))]


def cumulative_training_steps(stage_steps, initialization=None):
    """Count each completed warm-start stage exactly once; accept old states."""
    if type(stage_steps) is not int or stage_steps < 0:
        raise ValueError("Training stage steps must be a nonnegative integer")
    if initialization is None:
        return stage_steps
    completed = initialization.get("completed_steps")
    cumulative = initialization.get("cumulative_steps", completed)
    if type(completed) is not int or completed < 0:
        raise ValueError("Parent completed_steps must be a nonnegative integer")
    if type(cumulative) is not int or cumulative < completed:
        raise ValueError("Parent cumulative_steps must be an integer at least completed_steps")
    return stage_steps + cumulative


def _validate_initialization(record, config):
    if record.get("model") != MODEL_ID or record.get("revision") != MODEL_REVISION:
        raise ValueError("Initial adapter model/revision differs from the approved base")
    if record.get("rank") != config.rank:
        raise ValueError("Initial adapter rank differs from training rank")
    digest = record.get("adapter_sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Initial adapter SHA256 is invalid")
    if not record.get("training_identity"):
        raise ValueError("Initial adapter lacks valid parent training identity/steps")
    cumulative_training_steps(0, record)


def initialization_record(adapter: Path, config: TrainingConfig) -> dict:
    adapter = Path(adapter).resolve()
    if adapter.is_dir():
        adapter = adapter / "pytorch_lora_weights.safetensors"
    parent = json.loads((adapter.parent / "training.json").read_text())
    digest = file_sha256(adapter)
    if parent.get("status") != "complete" or parent.get("adapter_sha256") != digest:
        raise ValueError("Initial adapter is not bound to a complete parent training record/SHA256")
    record = {"adapter_file": str(adapter), "adapter_sha256": digest,
              "training_identity": parent.get("identity"), "completed_steps": parent.get("completed_steps"),
              "cumulative_steps": parent.get("cumulative_steps", parent.get("completed_steps")),
              "model": parent.get("model"), "revision": parent.get("revision"),
              "rank": parent.get("config", {}).get("rank")}
    _validate_initialization(record, config)
    return record


def load_resume_state(resume, config, metadata):
    import torch
    state = torch.load(resume, map_location="cpu", weights_only=True)
    if state.get("sampler_version", SAMPLER_VERSION) != SAMPLER_VERSION:
        raise ValueError("Resume checkpoint uses an incompatible sampler version")
    initialization = state.get("initialization")
    if initialization is not None:
        _validate_initialization(initialization, config)
    digest = initialization["adapter_sha256"] if initialization else None
    if state.get("identity") != training_identity(config, metadata, init_adapter_sha256=digest):
        raise ValueError("Resume checkpoint does not match model, dataset, training configuration, or sampler version")
    if not isinstance(state.get("step"), int) or not 0 <= state["step"] <= config.steps:
        raise ValueError("Resume checkpoint step is outside the requested training run")
    return state


def load_initial_adapter_weights(unet, initialization):
    from safetensors.torch import load_file
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    if file_sha256(Path(initialization["adapter_file"])) != initialization["adapter_sha256"]:
        raise ValueError("Initial adapter SHA256 changed before weight loading")
    source = load_file(initialization["adapter_file"], device="cpu")
    if any(not key.startswith("unet.") for key in source):
        raise ValueError("Initial adapter must contain only the team's UNet LoRA weights")
    converted = convert_unet_state_dict_to_peft({key.removeprefix("unet."): value for key, value in source.items()})
    expected = get_peft_model_state_dict(unet)
    if set(expected) != set(converted) or any(expected[key].shape != converted[key].shape for key in expected):
        raise ValueError("Initial adapter tensors do not match the configured UNet LoRA architecture/rank")
    set_peft_model_state_dict(unet, converted)


def load_foreground_mask(row: dict, *, resolution: int):
    """Recheck the exact bytes immediately before caching a validated L mask."""
    from PIL import Image
    path = Path(row["foreground_mask_path"])
    raw = path.read_bytes()
    expected = row["verified_foreground_mask_sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Foreground mask SHA256/hash mismatch: {path.name}")
    with Image.open(io.BytesIO(raw)) as source:
        if source.mode != "L" or source.size != (resolution, resolution):
            raise ValueError("Foreground mask must be an L image matching the training image dimensions/resolution")
        return source.copy()


def latent_foreground_mask(mask, size, *, flipped=False):
    """Apply the image's flip before preserving alpha coverage at latent scale."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import ImageOps
    if mask.mode != "L" or len(size) != 2 or any(type(value) is not int or value < 1 for value in size):
        raise ValueError("An L alpha mask and a positive latent height/width are required")
    transformed = ImageOps.mirror(mask) if flipped else mask
    values = torch.from_numpy(np.array(transformed, dtype=np.float32, copy=True)).div(255)
    return F.interpolate(values[None, None], size=tuple(size), mode="area")


def denoising_loss(prediction, target, *, foreground_mask=None, foreground_weight=1):
    """Normalized alpha weighting without changing the legacy MSE operation."""
    import torch
    import torch.nn.functional as F
    _validate_foreground_weight(foreground_weight)
    if foreground_weight == 1:
        return F.mse_loss(prediction.float(), target.float())
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Weighted denoising expects matching NCHW prediction/target tensors")
    expected = (prediction.shape[0], 1, prediction.shape[2], prediction.shape[3])
    if foreground_mask is None or tuple(foreground_mask.shape) != expected:
        raise ValueError("Foreground mask must have shape N1HW matching the denoising tensors")
    mask = foreground_mask.to(device=prediction.device, dtype=torch.float32)
    if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        raise ValueError("Foreground alpha mask must be finite and in [0,1]")
    weights = 1 + (foreground_weight - 1) * mask
    errors = (prediction.float() - target.float()).square().mean(dim=1, keepdim=True)
    return (errors * weights).sum() / weights.sum()


def load_training_rows(metadata: Path, *, foreground_weight=1, resolution=512) -> list[dict]:
    _validate_foreground_weight(foreground_weight)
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
        verified = {**row, "image_path": str(image), "verified_sha256": actual_hash}
        if foreground_weight != 1:
            from PIL import Image, ImageOps
            name, digest = row.get("foreground_mask_file_name"), row.get("foreground_mask_sha256")
            if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Foreground mask requires a safe relative foreground_mask_file_name")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Foreground mask requires a valid foreground_mask_sha256")
            path = metadata.parent / name
            if any(part.is_symlink() for part in [path, *path.parents] if part.is_relative_to(metadata.parent)):
                raise ValueError("Foreground mask symlinks are not permitted")
            path = path.resolve()
            if not path.is_relative_to(metadata.parent) or not path.is_file():
                raise ValueError("Invalid foreground mask path")
            with Image.open(image) as source:
                if ImageOps.exif_transpose(source).size != (resolution, resolution):
                    raise ValueError("Training image dimensions must match the foreground mask canvas/resolution")
            verified.update(foreground_mask_path=str(path), verified_foreground_mask_sha256=digest)
            load_foreground_mask(verified, resolution=resolution)
        rows.append(verified)
    if not rows:
        raise ValueError("Training dataset is empty")
    return rows


def validate_adapter_update(delta: float, *, completed_before: int, requested_steps: int):
    if not math.isfinite(delta) or delta < 0:
        raise RuntimeError("Adapter weights contain an invalid change")
    if delta == 0 and completed_before < requested_steps:
        raise RuntimeError("Training did not change the adapter weights")


def train(data: Path, output: Path, config: TrainingConfig, resume: Path | None = None,
          init_adapter: Path | None = None) -> dict:
    if resume is not None and init_adapter is not None:
        raise ValueError("--init-adapter and --resume are mutually exclusive")
    config.validate()
    metadata = Path(data) / "metadata.jsonl"
    rows = load_training_rows(metadata, foreground_weight=config.foreground_weight, resolution=config.resolution)
    state = load_resume_state(resume, config, metadata) if resume is not None else None
    initialization = state.get("initialization") if state is not None else (
        initialization_record(init_adapter, config) if init_adapter is not None else None)
    identity = training_identity(config, metadata, init_adapter_sha256=(initialization["adapter_sha256"] if initialization else None))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training.json").exists() and resume is None:
        raise ValueError("Output already contains a training run; use a new directory or --resume")

    import importlib.metadata
    import numpy as np
    import torch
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
    cached_species = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            with Image.open(row["image_path"]) as source:
                rgba = ImageOps.exif_transpose(source).convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
                image = ImageOps.fit(image, (config.resolution, config.resolution), method=Image.Resampling.LANCZOS)
            mask = (load_foreground_mask(row, resolution=config.resolution)
                    if config.foreground_weight != 1 else None)
            tokens = tokenizer(row["text"], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(device)
            embedding = encoder(tokens)[0].cpu()
            for flipped in [False, True]:
                augmented = ImageOps.mirror(image) if flipped else image
                pixels = torch.from_numpy(np.array(augmented, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float16)
                latent = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                latent_mask = (latent_foreground_mask(mask, tuple(latent.shape[-2:]), flipped=flipped)
                               if mask is not None else None)
                cached.append((latent.cpu(), embedding, latent_mask))
                cached_species.append(row.get("species", row["text"]))
            print(f"Cached {index + 1}/{len(rows)}: {row.get('species', row['text'])}", flush=True)
    del vae, encoder
    torch.cuda.empty_cache()
    unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", **common).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=config.rank, lora_alpha=config.rank, init_lora_weights="gaussian", target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    trainable = [p for p in unet.parameters() if p.requires_grad]
    for parameter in trainable:
        parameter.data = parameter.data.float()
    if initialization is not None and resume is None:
        load_initial_adapter_weights(unet, initialization)
    unet.enable_gradient_checkpointing()
    unet.train()
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    first_step = 0
    if resume is not None:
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
        "sampler_version": SAMPLER_VERSION,
        "initialization": initialization,
        "model": MODEL_ID, "revision": MODEL_REVISION, "config": training_config_dict(config),
        "training_objective": training_objective(config),
        "dataset_metadata_sha256": file_sha256(metadata),
        "verified_training_image_sha256": [row["verified_sha256"] for row in rows],
        "dataset_provenance_sha256": file_sha256(Path(data) / "provenance.json") if (Path(data) / "provenance.json").exists() else None,
        "training_images": len(rows), "cached_variants": len(cached),
        "prepared_training_images": len(rows),
        "unique_source_images": len({row.get("source_sha256") or row["verified_sha256"] for row in rows}),
        "sampling": "uniform species then uniform prepared row/flip; equal-count legacy RNG preserved",
        "species": sorted({row.get("species", "unknown") for row in rows}),
        "independent_validation": "No independent image holdout was constructed; prepared augmentation/flip variants are training data, not holdout images.",
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]},
        "precision": "fp16 frozen weights/autocast; fp32 LoRA and optimizer; GradScaler",
        "attention_backend": "PyTorch scaled_dot_product_attention (Diffusers default)",
        "training_reference": "https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py",
    }
    if config.foreground_weight != 1:
        record["verified_foreground_mask_sha256"] = [row["verified_foreground_mask_sha256"] for row in rows]
    atomic_json(output / "training.json", record)

    def save(step: int, destination: Path, include_state: bool):
        destination.mkdir(parents=True, exist_ok=True)
        adapter = get_peft_model_state_dict(unet)
        StableDiffusionPipeline.save_lora_weights(destination, unet_lora_layers=convert_state_dict_to_diffusers(adapter), safe_serialization=True)
        if include_state:
            state = {"identity": identity, "sampler_version": SAMPLER_VERSION, "initialization": initialization, "step": step, "adapter": {k: v.cpu() for k, v in adapter.items()}, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "python_rng": rng.getstate()}
            temporary = destination / "state.tmp"
            torch.save(state, temporary)
            temporary.replace(destination / "state.pt")

    print(f"Training {len(trainable)} adapter tensors / {record['trainable_parameters']:,} parameters for {config.steps} steps", flush=True)
    sampler = SpeciesBalancedSampler(cached_species)
    with (output / "loss.jsonl").open("a" if resume else "w", buffering=1) as log:
        for step in range(first_step + 1, config.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0.0
            for _ in range(config.accumulation):
                clean, embedding, foreground_mask = cached[sampler.choose(rng)]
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
                    loss = denoising_loss(prediction, target, foreground_mask=foreground_mask,
                                          foreground_weight=config.foreground_weight) / config.accumulation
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
    record.update(status="complete", completed_steps=config.steps, cumulative_steps=cumulative_training_steps(config.steps, initialization), continued_from_step=first_step, elapsed_seconds=time.monotonic() - start_time, peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(), adapter_delta_squared_norm=changed, adapter_sha256=file_sha256(output / "pytorch_lora_weights.safetensors"))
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
    parser.add_argument("--foreground-weight", type=float, default=1,
                        help="Native-alpha foreground weight relative to background (default: legacy 1:1 MSE)")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--init-adapter", type=Path, help="Warm start from our completed compatible adapter with fresh optimizer/RNG")
    args = parser.parse_args()
    config = TrainingConfig(steps=args.steps, rank=args.rank, learning_rate=args.learning_rate, resolution=args.resolution, accumulation=args.accumulation, seed=args.seed, checkpoint_every=args.checkpoint_every, foreground_weight=args.foreground_weight)
    train(args.data, args.output, config, args.resume, args.init_adapter)


if __name__ == "__main__":
    main()
