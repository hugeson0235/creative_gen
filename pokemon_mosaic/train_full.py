"""Fine-tune every weight of the pristine, pinned SD2 denoising UNet."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
import random
import re
import shutil
import signal
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .core import MODEL_ID, MODEL_REVISION, atomic_json, file_sha256
from .train import (
    SAMPLER_VERSION,
    SpeciesBalancedSampler,
    TrainingConfig,
    denoising_loss,
    latent_foreground_mask,
    load_foreground_mask,
    load_training_rows,
    training_objective,
)

TARGET_STEPS = 65_536
TRAINING_METHOD = "full_unet_finetune"
UNET_WEIGHTS = Path("unet/diffusion_pytorch_model.safetensors")
UNET_CONFIG = Path("unet/config.json")
BASE_WEIGHTS = "unet/diffusion_pytorch_model.fp16.safetensors"
SCHEMA_VERSION = 1
MAX_CONSECUTIVE_SKIPS = 8
OPTIMIZER_OPTIONS = {"scale_parameter": False, "relative_step": False, "weight_decay": 0.01}
MAX_GRADIENT_NORM = 1.0


@dataclass(frozen=True)
class FullTrainingConfig:
    learning_rate: float = 1e-5
    resolution: int = 512
    accumulation: int = 1
    foreground_weight: float = 4.0
    seed: int = 2026
    checkpoint_every: int = 1000
    gradient_checkpointing: bool = True
    development_pilot: bool = False

    def objective_config(self):
        config = TrainingConfig(resolution=self.resolution, learning_rate=self.learning_rate,
                                accumulation=self.accumulation, checkpoint_every=self.checkpoint_every,
                                foreground_weight=self.foreground_weight)
        config.validate()
        return config


@dataclass
class Progress:
    completed_steps: int = 0
    attempted_steps: int = 0
    skipped_steps: int = 0
    consecutive_skips: int = 0
    training_seconds: float = 0.0
    elapsed_seconds: float = 0.0

    def validate(self, target_steps):
        counts = (self.completed_steps, self.attempted_steps, self.skipped_steps, self.consecutive_skips)
        if (any(type(count) is not int or count < 0 for count in counts)
                or self.completed_steps > target_steps or self.consecutive_skips > self.skipped_steps
                or self.attempted_steps != self.completed_steps + self.skipped_steps):
            raise ValueError("Checkpoint has invalid optimizer step counters")
        if not 0 <= self.training_seconds <= self.elapsed_seconds < math.inf:
            raise ValueError("Checkpoint has invalid timing")


def build_optimizer(parameters, learning_rate):
    """Factor each convolution across output channels and all kernel inputs."""
    import torch
    from transformers.optimization import Adafactor

    optimized = []
    kernel_views = []
    for parameter in parameters:
        if parameter.ndim > 2:
            matrix = torch.nn.Parameter(parameter.detach().view(parameter.shape[0], -1))
            kernel_views.append((parameter, matrix))
            optimized.append(matrix)
        else:
            optimized.append(parameter)
    optimizer = Adafactor(optimized, lr=learning_rate, **OPTIMIZER_OPTIONS)

    def bind_kernel_gradients(_optimizer, _args, _kwargs):
        for parameter, matrix in kernel_views:
            matrix.grad = parameter.grad.reshape_as(matrix)

    def release_kernel_gradients(_optimizer, _args, _kwargs):
        for _, matrix in kernel_views:
            matrix.grad = None

    optimizer.register_step_pre_hook(bind_kernel_gradients)
    optimizer.register_step_post_hook(release_kernel_gradients)
    return optimizer


def finish_optimizer_step(parameters, optimizer, loss, progress):
    """Reject a nonfinite/empty update before changing any optimizer state."""
    import torch

    if any(parameter.grad is None for parameter in parameters):
        raise RuntimeError("Full UNet update has missing gradients")
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, MAX_GRADIENT_NORM, foreach=True))
    progress.attempted_steps += 1
    if not math.isfinite(loss) or not math.isfinite(gradient_norm) or gradient_norm <= 0:
        progress.skipped_steps += 1
        progress.consecutive_skips += 1
        return None
    optimizer.step()
    progress.completed_steps += 1
    progress.consecutive_skips = 0
    return gradient_norm


def checkpoint_paths(checkpoints):
    return [path for path in checkpoints.glob("checkpoint-*")
            if path.is_dir() and re.fullmatch(r"checkpoint-[0-9]+-[0-9]+", path.name)]


def save_checkpoint(checkpoints, unet, identity, progress, state):
    import torch

    checkpoints.mkdir(parents=True, exist_ok=True)
    destination = checkpoints / f"checkpoint-{progress.completed_steps:05d}-{progress.attempted_steps:05d}"
    if destination.exists():
        return destination
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=checkpoints) as temporary:
        staging = Path(temporary)
        unet.save_pretrained(staging / "unet", safe_serialization=True)
        torch.save(state, staging / "state.pt")
        record = {
            "schema_version": SCHEMA_VERSION, "identity": identity, "progress": asdict(progress),
            "unet_sha256": file_sha256(staging / UNET_WEIGHTS),
            "unet_config_sha256": file_sha256(staging / UNET_CONFIG),
            "state_sha256": file_sha256(staging / "state.pt"),
        }
        atomic_json(staging / "checkpoint.json", record)
        staging.replace(destination)
    # A previous checkpoint remains available until a new one is committed.
    for previous in checkpoint_paths(checkpoints):
        if previous != destination:
            shutil.rmtree(previous)
    return destination


def load_checkpoint(checkpoint, identity, target_steps):
    import torch

    record = json.loads((checkpoint / "checkpoint.json").read_text())
    if record.get("schema_version") != SCHEMA_VERSION or record.get("identity") != identity:
        raise ValueError("Checkpoint identity does not match the model, data and training configuration")
    Progress(**record["progress"]).validate(target_steps)
    for path, name in ((UNET_WEIGHTS, "unet_sha256"), (Path("state.pt"), "state_sha256"),
                       (UNET_CONFIG, "unet_config_sha256")):
        if file_sha256(checkpoint / path) != record[name]:
            raise ValueError(f"Checkpoint integrity check failed for {path}")
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    return record, state


def publish_unet(checkpoint, output):
    record = json.loads((checkpoint / "checkpoint.json").read_text())
    (output / "unet").mkdir(parents=True, exist_ok=True)
    for relative in (UNET_WEIGHTS, UNET_CONFIG):
        source, destination = checkpoint / relative, output / relative
        staging = destination.with_suffix(".tmp")
        staging.unlink(missing_ok=True)
        os.link(source, staging)
        staging.replace(destination)
    return {name: record[name] for name in ("unet_sha256", "unet_config_sha256")}


def conditioning_cache(rows, config, device, hub_options):
    import numpy as np
    import torch
    from diffusers import AutoencoderKL
    from PIL import Image, ImageOps
    from transformers import CLIPTextModel, CLIPTokenizer

    options = {**hub_options, "variant": "fp16", "torch_dtype": torch.float16}
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", **options).to(device)
    encoder = CLIPTextModel.from_pretrained(MODEL_ID, subfolder="text_encoder", **options).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer", **hub_options)
    vae.requires_grad_(False).eval()
    encoder.requires_grad_(False).eval()
    cache_rng = torch.Generator(device=device).manual_seed(config.seed)
    cached = []
    with torch.no_grad():
        for index, row in enumerate(rows, start=1):
            raw = Path(row["image_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["verified_sha256"]:
                raise ValueError(f"Training image changed while preparing conditioning: {row['file_name']}")
            with Image.open(io.BytesIO(raw)) as source:
                rgba = ImageOps.exif_transpose(source).convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
                image = ImageOps.fit(image, (config.resolution, config.resolution), method=Image.Resampling.LANCZOS)
            mask = (load_foreground_mask(row, resolution=config.resolution)
                    if config.foreground_weight != 1 else None)
            tokens = tokenizer(row["text"], max_length=tokenizer.model_max_length, padding="max_length",
                               truncation=True, return_tensors="pt").input_ids.to(device)
            embedding = encoder(tokens)[0].cpu()
            for flipped in (False, True):
                augmented = ImageOps.mirror(image) if flipped else image
                pixels = torch.from_numpy(np.array(augmented, dtype=np.float32) / 127.5 - 1)
                pixels = pixels.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float16)
                latent = vae.encode(pixels).latent_dist.sample(generator=cache_rng) * vae.config.scaling_factor
                latent_mask = (latent_foreground_mask(mask, tuple(latent.shape[-2:]), flipped=flipped)
                               if mask is not None else None)
                cached.append((latent.cpu(), embedding, latent_mask))
            if index == 1 or index % 100 == 0 or index == len(rows):
                print(f"Cached conditioning for {index}/{len(rows)} training images", flush=True)
    return cached


def audit_dense_weights(base_weights, trained_weights):
    import torch
    from safetensors import safe_open

    changed = 0
    squared_delta = 0.0
    with safe_open(base_weights, framework="pt", device="cpu") as base, \
            safe_open(trained_weights, framework="pt", device="cpu") as trained:
        if set(base.keys()) != set(trained.keys()):
            raise RuntimeError("Trained checkpoint keys do not match the pristine SD2 UNet")
        for key in base.keys():
            delta = trained.get_tensor(key) - base.get_tensor(key).float()
            norm = float(torch.linalg.vector_norm(delta))
            if not math.isfinite(norm):
                raise RuntimeError(f"Dense checkpoint contains a nonfinite parameter change in {key}")
            changed += int(norm > 0)
            squared_delta += norm * norm
    if not changed:
        raise RuntimeError("The dense checkpoint did not change the pristine UNet weights")
    return {"changed_unet_tensors": changed, "unet_delta_squared_norm": squared_delta}


def restore_log(log, attempted_steps):
    """Discard any records written after the latest committed checkpoint."""
    log.seek(0)
    while True:
        offset = log.tell()
        line = log.readline()
        if not line:
            return
        try:
            attempt = json.loads(line)["attempted_steps"]
        except (json.JSONDecodeError, KeyError):
            attempt = attempted_steps + 1
        if attempt > attempted_steps:
            log.seek(offset)
            log.truncate()
            return


def train(data, output, config=FullTrainingConfig(), *, target_steps=TARGET_STEPS, resume=False, stop_after=None,
          local_files_only=False):
    objective = config.objective_config()
    if type(target_steps) is not int or target_steps < 1:
        raise ValueError("target_steps must be a positive number of optimizer updates")
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError("stop_after must be a positive number of optimizer updates")
    if config.development_pilot and stop_after is None:
        raise ValueError("A development pilot requires --stop-after")
    data, output = Path(data).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Training is already active in {output}") from exc
        return _train_locked(data, output, config, objective, target_steps, resume, stop_after, local_files_only)


def _train_locked(data, output, config, objective, target_steps, resume, stop_after, local_files_only):
    import torch
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from huggingface_hub import hf_hub_download

    started = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Dense SD2 training requires a CUDA GPU with native bfloat16 support")
    device = torch.device("cuda")
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    sampler_rng = random.Random(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()

    metadata = data / "metadata.jsonl"
    manifest_sha = file_sha256(metadata)
    rows = load_training_rows(metadata, foreground_weight=config.foreground_weight, resolution=config.resolution)
    if file_sha256(metadata) != manifest_sha:
        raise ValueError("Dataset metadata changed while validating the corpus")
    provenance = data / "provenance.json"
    options = {"revision": MODEL_REVISION, "local_files_only": local_files_only}
    base_weights = hf_hub_download(MODEL_ID, BASE_WEIGHTS, **options)
    contract = {
        "schema_version": SCHEMA_VERSION, "model": MODEL_ID, "revision": MODEL_REVISION,
        "initialization": "pristine_pretrained", "base_unet_weights_sha256": file_sha256(base_weights),
        "training_method": TRAINING_METHOD, "target_steps": target_steps,
        "config": asdict(config), "training_objective": training_objective(objective),
        "optimizer": {"name": "Adafactor", "implementation": "transformers", **OPTIMIZER_OPTIONS,
                      "convolution_factors": "output channels by flattened input channels and kernel coordinates",
                      "max_gradient_norm": MAX_GRADIENT_NORM},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "diffusers", "transformers", "Pillow")},
        "sampler_version": SAMPLER_VERSION, "dataset_metadata_sha256": manifest_sha,
        "dataset_provenance_sha256": file_sha256(provenance) if provenance.is_file() else None,
        "verified_training_image_sha256": [row["verified_sha256"] for row in rows],
        "verified_foreground_mask_sha256": [row["verified_foreground_mask_sha256"] for row in rows]
        if config.foreground_weight != 1 else None,
    }
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    record_path = output / "training.json"
    checkpoints = output / "checkpoints"
    previous = json.loads(record_path.read_text()) if record_path.exists() else None
    if previous and (not resume or previous.get("identity") != identity):
        raise ValueError("Output contains a run with a different identity, or --resume was omitted")
    if resume and previous is None:
        raise ValueError("No existing run to resume")
    if previous and previous.get("status") == "complete":
        for path, name in ((UNET_WEIGHTS, "unet_sha256"), (UNET_CONFIG, "unet_config_sha256")):
            if file_sha256(output / path) != previous[name]:
                raise ValueError(f"Completed dense UNet hash mismatch for {path}")
        return previous

    for staging in checkpoints.glob(".staging-*"):
        shutil.rmtree(staging)
    checkpoint = max(checkpoint_paths(checkpoints), default=None,
                     key=lambda directory: tuple(int(value) for value in directory.name.split("-")[1:]))
    if checkpoint is not None and not resume:
        raise ValueError("Output already contains a checkpoint")
    if checkpoint is None:
        progress, state = Progress(), None
    else:
        checkpoint_record, state = load_checkpoint(checkpoint, identity, target_steps)
        progress = Progress(**checkpoint_record["progress"])
    initial_steps = progress.completed_steps
    initial_elapsed = progress.elapsed_seconds
    if previous and checkpoint is not None and previous.get("checkpoint") == str(checkpoint.relative_to(output)):
        initial_elapsed = max(initial_elapsed, previous["elapsed_seconds"])

    record = {
        **contract, **asdict(progress), "status": "training", "identity": identity,
        "started_at_unix": previous["started_at_unix"] if previous else time.time(),
        "continued_from_step": initial_steps, "training_images": len(rows), "cached_variants": 2 * len(rows),
        "unique_source_images": len({row.get("source_sha256") or row["verified_sha256"] for row in rows}),
        "species": sorted({row.get("species", row["text"]) for row in rows}),
        "trainable_components": ["unet"], "frozen_components": ["vae", "text_encoder"],
        "precision": "FP32 UNet weights, gradients and optimizer; BF16 CUDA autocast; FP16 frozen conditioning",
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    atomic_json(record_path, record)

    caching_started = time.monotonic()
    cached = conditioning_cache(rows, config, device, options) if initial_steps < target_steps else []
    cache_seconds = time.monotonic() - caching_started
    torch.cuda.empty_cache()
    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler", **options)
    prediction_type = scheduler.config.prediction_type
    if prediction_type not in {"epsilon", "v_prediction"}:
        raise ValueError(f"Unsupported scheduler prediction type {prediction_type}")
    if checkpoint is None:
        unet = UNet2DConditionModel.from_pretrained(MODEL_ID, subfolder="unet", variant="fp16", **options)
    else:
        unet = UNet2DConditionModel.from_pretrained(checkpoint, subfolder="unet", local_files_only=True)
    unet.to(device=device, dtype=torch.float32).requires_grad_(True).train()
    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    parameters = list(unet.parameters())
    optimizer = build_optimizer(parameters, config.learning_rate)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        sampler_rng.setstate(state["sampler_rng"])
        del state
    record.update(trainable_parameters=sum(parameter.numel() for parameter in parameters),
                  trainable_parameter_tensors=len(parameters), prediction_type=prediction_type,
                  conditioning_cache_build_seconds=cache_seconds)
    atomic_json(record_path, record)
    print(f"Training all {record['trainable_parameters']:,} UNet parameters from step {initial_steps}", flush=True)

    def save(step_status):
        progress.elapsed_seconds = initial_elapsed + time.monotonic() - started
        unet.zero_grad(set_to_none=True)
        location = save_checkpoint(checkpoints, unet, identity, progress, {
            "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(), "sampler_rng": sampler_rng.getstate(),
        })
        rate = progress.completed_steps / progress.training_seconds if progress.training_seconds else 0
        record.update(asdict(progress), status=step_status, checkpoint=str(location.relative_to(output)),
                      optimizer_updates_per_second=rate,
                      estimated_training_seconds_remaining=(target_steps - progress.completed_steps) / rate if rate else None,
                      peak_allocated_bytes=max(torch.cuda.max_memory_allocated(), (previous or {}).get("peak_allocated_bytes", 0)),
                      peak_reserved_bytes=max(torch.cuda.max_memory_reserved(), (previous or {}).get("peak_reserved_bytes", 0)))
        if rate and step_status != "training":
            record.update(audit_dense_weights(base_weights, location / UNET_WEIGHTS))
        if step_status == "complete":
            record.update(publish_unet(location, output))
        record["elapsed_seconds"] = initial_elapsed + time.monotonic() - started
        atomic_json(record_path, record)
        print(json.dumps({key: record[key] for key in ("status", "completed_steps", "checkpoint",
                                                     "optimizer_updates_per_second", "peak_allocated_bytes")}), flush=True)

    segment_end = min(target_steps, initial_steps + stop_after) if stop_after is not None else target_steps
    if config.development_pilot and segment_end >= target_steps:
        raise ValueError("Development pilots cannot publish a full-trained checkpoint")
    ending = False

    def stop_at_update_boundary(_signum, _frame):
        nonlocal ending
        ending = True

    previous_signal = signal.signal(signal.SIGTERM, stop_at_update_boundary)
    try:
        if cached:
            species = [row.get("species", row["text"]) for row in rows for _ in range(2)]
            sampler = SpeciesBalancedSampler(species)
            (output / "loss.jsonl").touch()
            with (output / "loss.jsonl").open("r+", buffering=1) as log:
                restore_log(log, progress.attempted_steps)
                while progress.completed_steps < segment_end and not ending:
                    step_started = time.monotonic()
                    unet.zero_grad(set_to_none=True)
                    losses = torch.zeros((), device=device)
                    for _ in range(config.accumulation):
                        clean, embedding, mask = cached[sampler.choose(sampler_rng)]
                        clean, embedding = clean.to(device), embedding.to(device)
                        noise = torch.randn_like(clean)
                        timesteps = torch.randint(scheduler.config.num_train_timesteps, (clean.shape[0],), device=device)
                        noisy = scheduler.add_noise(clean, noise, timesteps)
                        target = scheduler.get_velocity(clean, noise, timesteps) if prediction_type == "v_prediction" else noise
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            prediction = unet(noisy, timesteps, encoder_hidden_states=embedding).sample
                        loss = denoising_loss(prediction, target, foreground_mask=mask,
                                              foreground_weight=config.foreground_weight) / config.accumulation
                        loss.backward()
                        losses += loss.detach()
                    loss_value = float(losses)
                    gradient_norm = finish_optimizer_step(parameters, optimizer, loss_value, progress)
                    torch.cuda.synchronize()
                    step_seconds = time.monotonic() - step_started
                    progress.training_seconds += step_seconds
                    stats = {"completed_steps": progress.completed_steps, "attempted_steps": progress.attempted_steps,
                             "loss": loss_value if math.isfinite(loss_value) else None, "gradient_norm": gradient_norm,
                             "optimizer_step_skipped": gradient_norm is None, "step_seconds": step_seconds,
                             "training_seconds": progress.training_seconds}
                    message = json.dumps(stats, allow_nan=False)
                    log.write(message + "\n")
                    if (progress.attempted_steps <= 10 or progress.attempted_steps % 25 == 0
                            or progress.completed_steps == segment_end or gradient_norm is None):
                        print(message, flush=True)
                    if progress.consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                        raise RuntimeError(f"Stopped after {MAX_CONSECUTIVE_SKIPS} consecutive invalid dense updates")
                    if (gradient_norm is not None and progress.completed_steps % config.checkpoint_every == 0
                            and progress.completed_steps < segment_end and not ending):
                        save("training")
        save("complete" if progress.completed_steps == target_steps else "paused")
    finally:
        signal.signal(signal.SIGTERM, previous_signal)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=TARGET_STEPS,
                        help="Total successful optimizer updates (default: %(default)s)")
    parser.add_argument("--resume", action="store_true", help="Resume the latest checkpoint in --output")
    parser.add_argument("--stop-after", type=int, help="Pause after this many additional successful updates")
    parser.add_argument("--learning-rate", type=float, default=FullTrainingConfig.learning_rate)
    parser.add_argument("--resolution", type=int, default=FullTrainingConfig.resolution)
    parser.add_argument("--accumulation", type=int, default=FullTrainingConfig.accumulation)
    parser.add_argument("--foreground-weight", type=float, default=FullTrainingConfig.foreground_weight)
    parser.add_argument("--seed", type=int, default=FullTrainingConfig.seed)
    parser.add_argument("--checkpoint-every", type=int, default=FullTrainingConfig.checkpoint_every)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--development-pilot", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    config = FullTrainingConfig(learning_rate=args.learning_rate, resolution=args.resolution,
                                accumulation=args.accumulation, foreground_weight=args.foreground_weight,
                                seed=args.seed, checkpoint_every=args.checkpoint_every,
                                gradient_checkpointing=not args.no_gradient_checkpointing,
                                development_pilot=args.development_pilot)
    train(args.data, args.output, config, target_steps=args.steps, resume=args.resume, stop_after=args.stop_after,
          local_files_only=args.local_files_only)


if __name__ == "__main__":
    main()
