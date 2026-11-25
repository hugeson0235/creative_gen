"""Prepare pinned native-alpha Pokémon depictions and balanced background variants.

These are training inputs only. The source repository's CC0 notice does not
establish permission to relicense the underlying Pokémon artwork.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import urllib.request

from PIL import Image, ImageDraw, ImageOps

from .evolution import predecessor_path
from .prompts import FEATURES, PALETTE, FAMILIES as EVOLUTION_FAMILIES


REVISION = "c0542f7c51215d9672439012838c99f520596cbd"
REPOSITORY = "https://github.com/PokeAPI/sprites"
RAW_ROOT = f"https://raw.githubusercontent.com/PokeAPI/sprites/{REVISION}"
FAMILIES = ("official-artwork", "dream-world", "home")
BACKGROUND_KEYS = ("white", "ivory", "warm-gray", "sand", "lavender", "sage")
STYLES = {"official-artwork": "official character illustration",
          "dream-world": "flat vector character illustration",
          "home": "three-dimensional character render"}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=9)
    return stream.getvalue()


def select_species(catalog: dict) -> list[dict]:
    """Select exactly the complete three-stage chains of the six gallery roots."""
    rows = {row["name"]: row for row in catalog["species"]}
    selected = set()
    for root, expected in EVOLUTION_FAMILIES.items():
        chain = list(reversed(predecessor_path(catalog, root)))
        if chain != expected:
            raise ValueError(f"Incomplete or unexpected evolution chain for {root}: {chain}")
        selected.update(chain)
    if len(selected) != 18 or not selected <= FEATURES.keys():
        raise ValueError("Expected diagnostic captions for exactly 18 species")
    return sorted((rows[name] for name in selected), key=lambda row: row["id"])


def fit_rgba(image: Image.Image, *, size: int = 512, padding_fraction: float = .1) -> Image.Image:
    """Fit the complete alpha bbox without stretching or changing foreground hue."""
    if size < 16 or not 0 <= padding_fraction < .4:
        raise ValueError("Invalid image size or padding")
    rgba = image.convert("RGBA")
    bounds = rgba.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("Empty transparent source")
    cropped = rgba.crop(bounds)
    limit = max(1, math.floor(size * (1 - 2 * padding_fraction)))
    scale = min(limit / cropped.width, limit / cropped.height)
    dimensions = (max(1, round(cropped.width * scale)), max(1, round(cropped.height * scale)))
    cropped = cropped.resize(dimensions, Image.Resampling.LANCZOS)
    result = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    result.paste(cropped, ((size - cropped.width) // 2, (size - cropped.height) // 2))
    return result


def _decode(raw: bytes, family: str) -> Image.Image:
    if family == "dream-world":
        import cairosvg
        from defusedxml import ElementTree

        root = ElementTree.fromstring(raw, forbid_dtd=True, forbid_entities=True, forbid_external=True)
        # No external resources or embedded raster images are needed by these vectors.
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1] in {"image", "script", "foreignObject"}:
                raise ValueError("Unsupported embedded SVG content")
            for key, value in element.attrib.items():
                if key.rsplit("}", 1)[-1] == "href" and not value.startswith("#"):
                    raise ValueError("External SVG resources are not permitted")
                if re.search(r"url\(\s*['\"]?(?!#)", value, re.I):
                    raise ValueError("External SVG resources are not permitted")
        viewbox = root.attrib.get("viewBox", "").replace(",", " ").split()
        if len(viewbox) != 4:
            raise ValueError("SVG must declare a finite viewBox")
        _, _, width, height = map(float, viewbox)
        if not all(math.isfinite(x) and x > 0 for x in (width, height)):
            raise ValueError("Invalid SVG dimensions")
        scale = 1024 / max(width, height)
        raw = cairosvg.svg2png(bytestring=raw, output_width=max(1, round(width * scale)),
                               output_height=max(1, round(height * scale)))
    with Image.open(io.BytesIO(raw)) as original:
        if original.width * original.height > 25_000_000:
            raise ValueError("Source image is too large")
        image = ImageOps.exif_transpose(original).convert("RGBA")
    alpha = image.getchannel("A").getextrema()
    if alpha[0] == 255 or alpha[1] == 0:
        raise ValueError("Source must have native nonempty transparency/alpha")
    return image


def prepare_sources(sources: list[dict], output: Path, catalog: dict, *,
                    license_bytes: bytes, size: int = 512) -> dict:
    """Prepare validated original bytes, preserving hashes before rasterization.

    ``sources`` contains species, id, family, url and raw bytes. Ordering does not
    affect output. Six background composites share one transparent depiction.
    """
    output = Path(output)
    selected = select_species(catalog)
    entries = {row["name"]: row for row in selected}
    expected = {(name, family) for name in entries for family in FAMILIES}
    keys = [(item["species"], item["family"]) for item in sources]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Source coverage must be exactly 18 species × three depiction families")
    for source in sources:
        if source["id"] != entries[source["species"]]["id"]:
            raise ValueError("Source species and numeric ID disagree")
    # Decode all inputs before any partial preparation can be mistaken for a dataset.
    decoded = {(item["species"], item["family"]): _decode(item["raw"], item["family"]) for item in sources}
    _write(output / "source/LICENCE.txt", license_bytes)
    rows, source_records = [], []
    for item in sorted(sources, key=lambda item: (item["id"], FAMILIES.index(item["family"]))):
        name, family = item["species"], item["family"]
        image = decoded[(name, family)]
        extension = "svg" if family == "dream-world" else "png"
        source_file = f"source/{family}/{item['id']}.{extension}"
        _write(output / source_file, item["raw"])
        fitted = fit_rgba(image, size=size)
        alpha_file = f"alpha/{name}-{family}.png"
        alpha_bytes = _png(fitted)
        _write(output / alpha_file, alpha_bytes)
        record = {"species": name, "pokemon_id": item["id"], "source_family": family,
                  "source_url": item["url"], "source_revision": REVISION,
                  "source_file": source_file, "source_sha256": _sha(item["raw"]),
                  "source_size": list(image.size), "source_alpha_extrema": list(image.getchannel("A").getextrema()),
                  "alpha_file_name": alpha_file, "alpha_sha256": _sha(alpha_bytes)}
        source_records.append(record)
        display = entries[name].get("display_name", name.title())
        for background in BACKGROUND_KEYS:
            palette = PALETTE[background]
            caption = (f"A full-body {STYLES[family]} of {display}, a Pokemon character, "
                       f"{FEATURES[name]}, centered on a plain {palette['name']} background.")
            canvas = Image.new("RGBA", (size, size), palette["hex"])
            canvas.alpha_composite(fitted)
            prepared = _png(canvas.convert("RGB"))
            file_name = f"images/{name}-{family}-{background}.png"
            _write(output / file_name, prepared)
            rows.append({**record, "file_name": file_name, "text": caption, "caption": caption,
                         "depiction_style": STYLES[family], "diagnostic_features": FEATURES[name],
                         "background_key": background, "background_name": palette["name"],
                         "background_hex": palette["hex"], "prepared_sha256": _sha(prepared),
                         "width": size, "height": size})
    metadata = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    _write(output / "metadata.jsonl", metadata)
    report = {"schema_version": 2, "source_repository": REPOSITORY, "source_revision": REVISION,
              "source_images": len(source_records), "prepared_variants": len(rows),
              "counts": dict(sorted(Counter(row["species"] for row in rows).items())),
              "background_counts": dict(sorted(Counter(row["background_key"] for row in rows).items())),
              "source_family_counts": dict(sorted(Counter(row["source_family"] for row in source_records).items())),
              "background_palette": {key: PALETTE[key] for key in BACKGROUND_KEYS},
              "size": size, "padding_fraction": .1, "metadata_sha256": _sha(metadata),
              "source_records": source_records, "native_alpha_preserved": True,
              "svg_rasterization": "CairoSVG 2.8.2, longest viewBox dimension 1024 pixels, aspect ratio preserved",
              "learned_preprocessing": False, "foreground_color_augmentation": False,
              "flips_counted_as_examples": False, "independent_angles_verified": False,
              "depiction_note": "Three depiction families per species; these are distinct assets/styles, not verified independent camera angles. Official artwork is the same source as the original HF starter depiction and is counted once.",
              "license": {"source_file": "source/LICENCE.txt", "sha256": _sha(license_bytes),
                          "source_url": f"{RAW_ROOT}/LICENCE.txt", "repository_declared_license": "CC0-1.0",
                          "artwork_notice": "All image contents within are Copyright The Pokémon Company.",
                          "underlying_artwork_rights_verified": False,
                          "note": "Repository CC0 and the explicit image copyright notice are separate facts; no independent artwork rights clearance is claimed."},
              "visual_origin": "Pinned PokeAPI official-artwork, Dream World vectors and HOME renders; no external generative-model data added. Individual upstream production histories have not been independently audited."}
    _write(output / "provenance.json", _json(report))
    return report


def _download(url: str, destination: Path) -> bytes:
    sidecar = destination.with_suffix(destination.suffix + ".download.json")
    if destination.exists() and sidecar.exists():
        recorded = json.loads(sidecar.read_text())
        raw = destination.read_bytes()
        if recorded == {"url": url, "sha256": _sha(raw)}:
            return raw
        raise ValueError(f"Cached source provenance mismatch: {destination}")
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PokemonMosaic/2.0 (pinned training artwork)"})
            with urllib.request.urlopen(request, timeout=45) as response:
                raw = response.read(10_000_001)
            if len(raw) > 10_000_000:
                raise ValueError("Source exceeds size limit")
            _write(destination, raw)
            _write(sidecar, _json({"url": url, "sha256": _sha(raw)}))
            return raw
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def contact_sheet(output: Path, destination: Path, catalog: dict) -> None:
    """Show all 54 depiction assets using the same ivory background."""
    output, destination = Path(output), Path(destination)
    rows = [json.loads(line) for line in (output / "metadata.jsonl").read_text().splitlines()]
    paths = {(row["species"], row["source_family"]): output / row["file_name"]
             for row in rows if row["background_key"] == "ivory"}
    cell, top = 156, 70
    sheet = Image.new("RGB", (9 * cell, 6 * (cell + 32) + top), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 7), "Pinned training depictions: 18 species / 3 asset families / 6 balanced backgrounds", fill="black")
    for index, key in enumerate(BACKGROUND_KEYS):
        left = 12 + index * 200
        draw.rectangle((left, 28, left + 32, 53), fill=PALETTE[key]["hex"], outline="#888888")
        draw.text((left + 38, 34), PALETTE[key]["name"], fill="black")
    for row_index, chain in enumerate(EVOLUTION_FAMILIES.values()):
        for stage_index, name in enumerate(chain):
            for family_index, family in enumerate(FAMILIES):
                x, y = (stage_index * 3 + family_index) * cell, top + row_index * (cell + 32)
                with Image.open(paths[(name, family)]) as image:
                    sheet.paste(image.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 4, y + cell + 1), name.title(), fill="black")
                draw.text((x + 4, y + cell + 14), family, fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=93)


def prepare_dataset(output: Path, catalog_path: Path, *, sheet_path: Path) -> dict:
    output = Path(output)
    catalog = json.loads(Path(catalog_path).read_text())
    jobs = []
    for row in select_species(catalog):
        for family in FAMILIES:
            extension = "svg" if family == "dream-world" else "png"
            relative = f"sprites/pokemon/other/{family}/{row['id']}.{extension}"
            jobs.append({"species": row["name"], "id": row["id"], "family": family,
                         "url": f"{RAW_ROOT}/{relative}",
                         "cache": output / f"source/{family}/{row['id']}.{extension}"})
    def fetch(job: dict) -> dict:
        return {key: value for key, value in job.items() if key != "cache"} | {"raw": _download(job["url"], job["cache"])}
    with ThreadPoolExecutor(max_workers=4) as executor:
        sources = list(executor.map(fetch, jobs))
    license_bytes = _download(f"{RAW_ROOT}/LICENCE.txt", output / "source/LICENCE.txt")
    report = prepare_sources(sources, output, catalog, license_bytes=license_bytes)
    contact_sheet(output, sheet_path, catalog)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/pokemon-v2"))
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.json"))
    parser.add_argument("--contact-sheet", type=Path, default=Path("runs/data-v2/contact-sheet.jpg"))
    args = parser.parse_args()
    report = prepare_dataset(args.output, args.catalog, sheet_path=args.contact_sheet)
    print(json.dumps({key: report[key] for key in ("source_images", "prepared_variants", "counts", "background_counts", "metadata_sha256")}, indent=2))


if __name__ == "__main__":
    main()
