"""Prepare pinned Pokémon training data; never use it as inference references.

The upstream CC0 label is a declaration, not verified artwork clearance.
Local class directories or metadata.jsonl datasets can replace this source.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import time
import unicodedata
import urllib.request
import warnings


DATASET = "not-lain/pokemon"
REVISION = "412f75080a8d685d318fea706172009fbc9a7e75"
PARQUET_SHA256 = "f339388331cf3a87456519c9a99d3ae5726e5f2969ecb36b7098a098e744c785"
STARTER_SPECIES = ["bulbasaur", "ivysaur", "venusaur", "charmander", "charmeleon", "charizard",
                   "squirtle", "wartortle", "blastoise"]


def normalize_species(value: str) -> str:
    """Normalize dataset labels into safe, stable filenames and species keys."""
    if not isinstance(value, str) or not value.strip() or any(c in value for c in ("/", "\\", "\x00")) or ".." in value:
        raise ValueError(f"Invalid species label: {value!r}")
    value = value.strip().lower().replace("♀", "-f").replace("♂", "-m")
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    value = value.replace("'", "").replace(".", "")
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    if not value:
        raise ValueError("Species label has no usable characters")
    return value


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _download(url: str, target: Path, expected_sha256: str | None = None) -> Path:
    if target.exists() and (not expected_sha256 or _sha(target) == expected_sha256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PokemonMosaic/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if expected_sha256 and _sha(temporary) != expected_sha256:
                raise ValueError("Pinned dataset download SHA256 mismatch")
            temporary.replace(target)
            return target
        except (OSError, ValueError):
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def _decode_image(raw: bytes, max_pixels: int):
    from PIL import Image, ImageOps

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as probe:
                if probe.width * probe.height > max_pixels or probe.width < 1 or probe.height < 1:
                    raise ValueError("Image exceeds permitted pixel count")
                if getattr(probe, "n_frames", 1) != 1:
                    raise ValueError("Animated training images are not supported")
                probe.verify()
            with Image.open(io.BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source).convert("RGBA")
                image.load()
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(image)
        return background.convert("RGB")
    except Exception as error:
        raise ValueError(f"Unsafe or corrupt training image: {error}") from error


def prepare_records(records, output: Path, species: list[str] | None = None, *,
                    provenance: dict | None = None, max_pixels: int = 25_000_000) -> dict:
    """Validate raw-byte records and atomically publish a training manifest.

    Image writes can precede validation completion; the manifest is published
    only when all requested species exist and all selected images decode.
    Duplicate byte-identical images within a species count once.
    """
    output = Path(output)
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    requested = {normalize_species(name) for name in species} if species is not None else None
    if requested == set():
        raise ValueError("A species subset must not be empty")
    rows = []
    counts: Counter[str] = Counter()
    seen = set()
    duplicates = 0
    for record in records:
        label = normalize_species(record.get("species", record.get("text", "")))
        if requested is not None and label not in requested:
            continue
        image_value = record["image"]
        raw = image_value.get("bytes") if isinstance(image_value, dict) else image_value
        if not isinstance(raw, bytes) or not raw:
            raise ValueError(f"Missing original image bytes for {label}")
        digest = hashlib.sha256(raw).hexdigest()
        if (label, digest) in seen:
            duplicates += 1
            continue
        image = _decode_image(raw, max_pixels)
        relative = f"images/{label}-{digest[:16]}.png"
        image_path = output / relative
        image_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = image_path.with_suffix(".tmp")
        image.save(temporary, format="PNG")
        temporary.replace(image_path)
        caption = record.get("caption") or f"An illustration of {label.replace('-', ' ').title()}, a Pokemon character."
        row = {"file_name": relative, "text": caption, "caption": caption, "species": label,
               "source_sha256": digest, "prepared_sha256": _sha(image_path),
               "width": image.width, "height": image.height}
        if record.get("source_provenance"):
            row["source_provenance"] = record["source_provenance"]
        rows.append(row)
        seen.add((label, digest))
        counts[label] += 1
    missing = (requested or set()) - counts.keys()
    if missing:
        raise ValueError(f"Requested species missing from dataset: {', '.join(sorted(missing))}")
    if not rows:
        raise ValueError("No training images found")
    rows.sort(key=lambda row: (row["species"], row["source_sha256"]))
    report = {**(provenance or {}), "schema_version": 1, "image_count": len(rows),
              "counts": dict(sorted(counts.items())), "duplicates_removed": duplicates,
              "singleton_species": sorted(name for name, count in counts.items() if count == 1),
              "independent_image_holdout": False,
              "holdout_note": "No independent holdout is constructed; augmentations are not independent source images.",
              "normalization": "EXIF orientation, RGBA composited on white, RGB PNG; no generative preprocessing",
              "requested_species": sorted(requested) if requested else None}
    _write_text(output / "metadata.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    report["metadata_sha256"] = _sha(output / "metadata.jsonl")
    _write_text(output / "provenance.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def _local_records(source: Path):
    source = source.resolve()
    manifest = source / "metadata.jsonl"
    if manifest.exists():
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        for row in rows:
            relative = Path(row["file_name"])
            path = (source / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(source):
                raise ValueError("Local metadata image escapes the source directory")
            label = row.get("species") or relative.parent.name
            yield {"species": label, "image": {"bytes": path.read_bytes()},
                   "caption": row.get("caption") or row.get("text"),
                   "source_provenance": row.get("source_provenance") or {
                       key: value for key, value in row.items() if key not in {"file_name", "species", "text", "caption"}}}
    else:
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                if not path.resolve().is_relative_to(source):
                    raise ValueError("Local image symlink escapes source directory")
                if path.parent == source:
                    raise ValueError("Local images must be in species-labelled directories or metadata.jsonl")
                yield {"species": path.parent.name, "image": {"bytes": path.read_bytes()}}


def prepare_dataset(output: Path, species: list[str] | None = None, *, source_dir: Path | None = None) -> dict:
    """Prepare a local dataset or pinned not-lain/pokemon (all species by default)."""
    output = Path(output)
    if source_dir is not None:
        source_dir = Path(source_dir).resolve()
        if not source_dir.is_dir():
            raise ValueError("Local dataset directory does not exist")
        if output.resolve().is_relative_to(source_dir):
            raise ValueError("Prepared output must be outside the source directory")
        provenance = {"source": "local", "source_directory": str(source_dir),
                      "declared_license": "per-image metadata if supplied; otherwise unspecified",
                      "underlying_artwork_provenance": "User-provided; not independently verified",
                      "underlying_artwork_rights_verified": False,
                      "synthetic_image_status": "User-provided; not independently verified"}
        return prepare_records(_local_records(source_dir), output, species, provenance=provenance)
    from pyarrow import parquet

    cache = output / "source"
    base_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
    card = _download(base_url + "/README.md", cache / "README.md")
    archive = _download(base_url + "/data/train-00000-of-00001.parquet", cache / "train.parquet", PARQUET_SHA256)
    provenance = {"source": f"https://huggingface.co/datasets/{DATASET}", "dataset_id": DATASET,
                  "revision": REVISION, "declared_license": "cc0-1.0",
                  "license_scope_note": "Uploader declaration; does not establish rights to underlying Pokemon artwork.",
                  "underlying_artwork_rights_verified": False,
                  "underlying_artwork_provenance": "Dataset card does not document source artists, permissions, or image-generation history.",
                  "synthetic_image_status": "Undocumented upstream; not independently verified",
                  "card_file": str(card.relative_to(output)), "card_sha256": _sha(card),
                  "source_file": str(archive.relative_to(output)), "source_file_sha256": _sha(archive),
                  "source_file_bytes": archive.stat().st_size}
    source_file = parquet.ParquetFile(archive)
    provenance["upstream_row_count"] = source_file.metadata.num_rows

    def rows():
        for batch in source_file.iter_batches(batch_size=32, columns=["image", "text"]):
            yield from batch.to_pylist()

    return prepare_records(rows(), output, species, provenance=provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/pokemon"))
    parser.add_argument("--species", nargs="+")
    parser.add_argument("--starters", action="store_true", help="Select the nine Kanto starter stages")
    parser.add_argument("--source-dir", type=Path, help="Local class-labelled image folders or metadata.jsonl")
    args = parser.parse_args()
    if args.starters and args.species:
        parser.error("Use --starters or --species, not both")
    report = prepare_dataset(args.output, STARTER_SPECIES if args.starters else args.species, source_dir=args.source_dir)
    print(json.dumps({key: report[key] for key in ("image_count", "counts", "singleton_species", "declared_license")}, indent=2))


if __name__ == "__main__":
    main()
