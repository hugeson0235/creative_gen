"""Small deterministic contracts shared by generation and reproducibility tools."""

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL_ID = "Manojb/stable-diffusion-2-base"
MODEL_REVISION = "64bf7b4f10eee35494b38d55c06c0c78cf8b44d0"


def stable_seed(master: int, *parts: str) -> int:
    payload = json.dumps([int(master), *map(str, parts)], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**63)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as target:
            json.dump(value, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class MosaicConfig:
    model: str = MODEL_ID
    revision: str = MODEL_REVISION
    method: str = "bootstrap"
    seed: int = 42
    steps: int = 30
    guidance: float = 7.5
    strength: float = 0.65
    grid: int = 4
    child_grid: int | None = None
    tile_size: int = 512
    expansion_fraction: float = 0.125
    max_nodes: int = 3
    guidance_weight: float = 0.5
    guidance_steps: int = 5
    schema_version: int = 1

    def validate(self) -> None:
        if self.model != MODEL_ID or self.revision != MODEL_REVISION:
            raise ValueError("This implementation supports the pinned approved SD2 base checkpoint")
        if self.method not in {"bootstrap", "guided"}:
            raise ValueError("method must be bootstrap or guided")
        if not isinstance(self.grid, int) or not 1 <= self.grid <= 32:
            raise ValueError("grid must be an integer between 1 and 32")
        if self.child_grid is not None and (not isinstance(self.child_grid, int) or not 1 <= self.child_grid <= 32):
            raise ValueError("child_grid must be an integer between 1 and 32, or None")
        if not isinstance(self.tile_size, int) or self.tile_size < 64 or self.tile_size % 8:
            raise ValueError("tile_size must be at least 64 and divisible by eight")
        if not isinstance(self.steps, int) or not 2 <= self.steps <= 1000:
            raise ValueError("steps must be between 2 and 1000")
        if not math.isfinite(self.strength) or not 0 < self.strength <= 1:
            raise ValueError("strength must be in (0, 1]")
        if int(self.steps * self.strength) < 1:
            raise ValueError("strength must retain at least one denoising step")
        if not math.isfinite(self.expansion_fraction) or not 0 <= self.expansion_fraction <= 1:
            raise ValueError("expansion_fraction must be in [0, 1]")
        if not isinstance(self.max_nodes, int) or not 1 <= self.max_nodes <= 10000:
            raise ValueError("max_nodes must be between 1 and 10000")
        for name in ["guidance", "guidance_weight"]:
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.guidance_steps, int) or self.guidance_steps < 0:
            raise ValueError("guidance_steps must be a nonnegative integer")

    def fingerprint(self) -> str:
        self.validate()
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()
