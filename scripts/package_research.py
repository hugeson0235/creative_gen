"""Create a deterministic source, trained-adapter and provenance research ZIP.

Run with --dry-run while generation is pending. Normal creation requires the
six-run verification report and corrected guided generation recipes. Full
gallery pixels are reproduced with the included scripts, not bundled here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

try:
    from .plot_gallery import comparison_sources
except ImportError:  # Direct CLI execution places scripts/ on sys.path.
    from plot_gallery import comparison_sources


# Deliberately enumerate paths: never recursively archive the workspace.
SOURCE_FILES = (
    "README.md", "CITATIONS.md", "pyproject.toml", "requirements.txt",
    "requirements.lock", "requirements-dev.txt",
    "docs/RESULTS.md",
    "docs/superpowers/specs/2026-11-25-pokemon-photomosaic-design.md",
    "docs/superpowers/plans/2026-11-25-pokemon-photomosaic.md",
    "pokemon_mosaic/__init__.py", "pokemon_mosaic/core.py",
    "pokemon_mosaic/data.py", "pokemon_mosaic/evolution.py",
    "pokemon_mosaic/train.py", "pokemon_mosaic/diffusion.py",
    "pokemon_mosaic/generate.py", "pokemon_mosaic/export.py", "pokemon_mosaic/gallery.py",
    "scripts/setup.sh", "scripts/generate_gallery.py", "scripts/verify_gallery.py",
    "scripts/browser_check.py", "scripts/package_research.py", "scripts/plot_gallery.py",
    "tests/__init__.py", "tests/test_core.py", "tests/test_data.py",
    "tests/test_evolution.py", "tests/test_training_config.py",
    "tests/test_diffusion_math.py", "tests/test_generation.py", "tests/test_gallery.py", "tests/test_research_tools.py", "tests/test_gallery_integrity.py",
    "web/package.json", "web/tests/viewer.test.mjs",
    "web/dist/index.html", "web/dist/styles.css", "web/dist/app.js", "web/dist/viewer.js",
    "models/pokemon-starters/pytorch_lora_weights.safetensors",
    "models/pokemon-starters/training.json", "models/pokemon-starters/loss.jsonl",
    "data/pokemon/provenance.json", "data/pokemon/metadata.jsonl", "data/catalog.json",
)
OPTIONAL_FILES = (
    "models/pokemon-starters/dataset-validation.json",
    "data/pokemon/source/README.md",
    "runs/browser/report.json", "runs/checks/python.log", "runs/checks/node.log",
)
RECIPES = tuple((species, method) for species in ("charizard", "venusaur", "blastoise")
                for method in ("bootstrap", "guided"))
ZIP_TIMESTAMP = (2000, 1, 1, 0, 0, 0)


def _safe_file(root: Path, relative: str) -> Path:
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Refusing symlink or path outside project: {relative}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing required bundle file: {relative}")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_training(root: Path) -> dict:
    training = json.loads((root / "models/pokemon-starters/training.json").read_text())
    if training.get("status") != "complete" or training.get("completed_steps") != 600:
        raise ValueError("Expected the completed 600-step starter training record")
    checks = {
        "models/pokemon-starters/pytorch_lora_weights.safetensors": training["adapter_sha256"],
        "data/pokemon/metadata.jsonl": training["dataset_metadata_sha256"],
        "data/pokemon/provenance.json": training["dataset_provenance_sha256"],
    }
    for relative, expected in checks.items():
        if _sha(_safe_file(root, relative)) != expected:
            raise ValueError(f"Training provenance hash mismatch: {relative}")
    return training


def _verified_gallery_files(root: Path, adapter_sha256: str) -> tuple[list[str], bool]:
    report_path = root / "runs/gallery-v1/verification.json"
    if not report_path.exists():
        return [], False
    _safe_file(root, "runs/gallery-v1/verification.json")
    report = json.loads(report_path.read_text())
    expected = set(RECIPES)
    recipe_rows = report.get("recipes", [])
    actual = {(row["species"], row["method"]) for row in recipe_rows}
    if (report.get("passed") is not True or actual != expected or len(recipe_rows) != 6
            or report.get("total_tiles") != 576):
        return [], False
    verified = {(row["species"], row["method"]): row for row in recipe_rows}
    selected = ["runs/gallery-v1/verification.json"]
    for species, method in RECIPES:
        directory = f"artifacts/gallery-v1/{species}/{method}"
        manifest_path = _safe_file(root, directory + "/manifest.json")
        run_path = _safe_file(root, directory + "/run.json")
        manifest = json.loads(manifest_path.read_text())
        run = json.loads(run_path.read_text())
        evidence = verified[(species, method)]
        if (evidence.get("manifest_sha256") != _sha(manifest_path)
                or evidence.get("run_json_sha256") != _sha(run_path)
                or evidence.get("run_hash") != manifest.get("run_hash")):
            return [], False
        if manifest.get("complete") is not True or manifest.get("adapter_sha256") != adapter_sha256:
            return [], False
        if method == "guided" and run.get("generation_version", 0) < 2:
            return [], False
        if run.get("config") != manifest.get("config") or run.get("run_hash") != manifest.get("run_hash"):
            return [], False
        selected.extend([directory + "/manifest.json", directory + "/run.json"])
    return selected, True


def collect_files(root: Path, *, require_complete: bool = True) -> tuple[list[Path], bool]:
    """Return validated project-relative files and final-gallery readiness."""
    root = Path(root).resolve()
    files = []
    for relative in SOURCE_FILES:
        _safe_file(root, relative)
        files.append(Path(relative))
    for relative in OPTIONAL_FILES:
        if (root / relative).exists():
            _safe_file(root, relative)
            files.append(Path(relative))
    training = _validate_training(root)
    verified, ready = _verified_gallery_files(root, training["adapter_sha256"])
    if require_complete and not ready:
        raise ValueError("Final gallery verification is pending or stale; use --dry-run until all six corrected recipes pass")
    if ready:
        image_path = _safe_file(root, "docs/figures/gallery-comparison.jpg")
        provenance_path = _safe_file(root, "docs/figures/gallery-comparison.json")
        provenance = json.loads(provenance_path.read_text())
        sources, _ = comparison_sources(root)
        if (provenance.get("schema_version") != 1
                or provenance.get("sources") != sources
                or provenance.get("image") != {"file_name": image_path.name, "sha256": _sha(image_path)}):
            raise ValueError("Comparison figure provenance is stale or does not match current verified sources")
        files.extend([Path("docs/figures/gallery-comparison.jpg"), Path("docs/figures/gallery-comparison.json")])
    files.extend(Path(relative) for relative in verified)
    return sorted(set(files), key=lambda path: path.as_posix()), ready


def create_bundle(root: Path, output: Path, *, require_complete: bool = True) -> dict:
    """Write a deterministic ZIP atomically, hashing the exact archived bytes."""
    root = Path(root).resolve()
    output = Path(output).resolve()
    files, ready = collect_files(root, require_complete=require_complete)
    payloads = {relative.as_posix(): _safe_file(root, relative.as_posix()).read_bytes() for relative in files}
    if output in [(root / relative).resolve() for relative in files]:
        raise ValueError("Bundle output cannot overwrite an included source file")
    payloads["BUNDLE_README.md"] = (
        "# Evolution Atlas research bundle\n\n"
        + ("Six final recipes passed the recorded artifact verification.\n\n" if ready else
           "DRAFT: final gallery verification is pending; this is not a completed gallery release.\n\n")
        + "Contents include source, environment pins, the actual trained UNet LoRA, training loss/metadata, "
          "and dataset provenance. BUNDLE_MANIFEST.json hashes every payload.\n\n"
          "Excluded: original/prepared training images, source Parquet, base-model weights, optimizer/RNG "
          "checkpoints, credentials, hosting configuration, and full generated gallery pixels. "
          "Included gallery manifests are research records; image paths become usable after regeneration.\n\n"
          "Read README.md and docs/RESULTS.md. Create the environment with bash scripts/setup.sh; "
          "the included adapter and catalog support generation directly. Reprepare the pinned image dataset only if retraining. "
          "Use python scripts/generate_gallery.py for both methods, then scripts/verify_gallery.py and "
          "the documented gallery-export command. Base-model access and CUDA hardware remain necessary.\n\n"
          "The dataset's CC0 label is an uploader declaration; underlying artwork permissions and synthetic-image "
          "history remain undocumented. This bundle does not certify course clearance or species accuracy.\n"
    ).encode()
    manifest = {"schema_version": 1, "final_gallery_verified": ready,
                "files": {name: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                          for name, raw in sorted(payloads.items())}}
    payloads["BUNDLE_MANIFEST.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, raw in sorted(payloads.items()):
                info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"output": str(output), "files": len(payloads), "bytes": output.stat().st_size,
            "sha256": _sha(output), "final_gallery_verified": ready}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="List safe inputs without writing an archive")
    args = parser.parse_args()
    if args.dry_run:
        files, ready = collect_files(args.root, require_complete=False)
        print(json.dumps({"final_gallery_verified": ready, "file_count": len(files),
                          "files": [path.as_posix() for path in files]}, indent=2))
    else:
        output = args.output or args.root / "deliverables/research.zip"
        print(json.dumps(create_bundle(args.root, output), indent=2))


if __name__ == "__main__":
    main()
