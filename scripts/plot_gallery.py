"""Render the three-species target/bootstrap/corrected-guided comparison on CPU."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path


SPECIES = ("charizard", "venusaur", "blastoise")


def _asset(directory: Path, relative: str) -> Path:
    path = directory / relative
    if Path(relative).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"Invalid gallery image path: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def comparison_sources(root: Path) -> tuple[list[dict], dict[str, bytes]]:
    """Snapshot and hash the six manifests, recipes, and displayed images.

    This part uses only the standard library, so the packager can validate a
    figure's inputs without importing a rendering or machine-learning runtime.
    """
    root = Path(root).resolve()
    sources = []
    images = {}
    for species in SPECIES:
        anchors = []
        for method in ("bootstrap", "guided"):
            directory = root / "artifacts/gallery-v1" / species / method
            manifest_path = _asset(directory, "manifest.json")
            recipe_path = _asset(directory, "run.json")
            manifest_bytes, recipe_bytes = manifest_path.read_bytes(), recipe_path.read_bytes()
            manifest, recipe = json.loads(manifest_bytes), json.loads(recipe_bytes)
            if manifest.get("complete") is not True:
                raise ValueError(f"Final run is incomplete: {species}/{method}")
            if method == "guided" and recipe.get("generation_version", 0) < 2:
                raise ValueError(f"Obsolete guidance-target recipe: {species}/{method}")
            if recipe.get("run_hash") != manifest.get("run_hash") or recipe.get("config") != manifest.get("config"):
                raise ValueError(f"Manifest and recipe do not match: {species}/{method}")
            node = manifest["nodes"][manifest["root_id"]]
            source = {"species": species, "method": method, "run_hash": manifest["run_hash"],
                      "manifest_path": manifest_path.relative_to(root).as_posix(),
                      "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                      "run_json_path": recipe_path.relative_to(root).as_posix(),
                      "run_json_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
                      "anchor_sha256": node["anchor_sha256"]}
            anchors.append(node["anchor_sha256"])
            for kind in ("target", "preview"):
                path = _asset(directory, node[kind])
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if node.get("asset_sha256", {}).get(path.name) != digest:
                    raise ValueError(f"Recorded source image hash mismatch: {species}/{method}/{kind}")
                relative = path.relative_to(root).as_posix()
                images[relative] = raw
                source[kind] = {"path": relative, "sha256": digest}
            sources.append(source)
        if anchors[0] != anchors[1]:
            raise ValueError(f"Methods do not share the same generated target: {species}")
    return sources, images


def render_comparison(root: Path, output: Path, *, panel_size: int = 320) -> dict:
    """Require all six final manifests before rendering any output.

    Resampling and labelled assembly only: no image generation or retouching.
    Each method is shown at the same thumbnail size despite native dimensions.
    """
    from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

    if not 128 <= panel_size <= 1024:
        raise ValueError("panel_size must be between 128 and 1024")
    root = Path(root).resolve()
    output = Path(output)
    sources, image_bytes = comparison_sources(root)
    by_recipe = {(source["species"], source["method"]): source for source in sources}
    rows = []
    for species in SPECIES:
        bootstrap = by_recipe[(species, "bootstrap")]
        guided = by_recipe[(species, "guided")]
        with Image.open(io.BytesIO(image_bytes[bootstrap["target"]["path"]])) as first, Image.open(io.BytesIO(image_bytes[guided["target"]["path"]])) as second:
            if first.size != second.size or ImageChops.difference(first.convert("RGB"), second.convert("RGB")).getbbox():
                raise ValueError(f"Methods' decoded targets differ: {species}")
        rows.append([bootstrap["target"]["path"], bootstrap["preview"]["path"], guided["preview"]["path"]])
    margin, row_label, header = 16, 112, 52
    width = row_label + 3 * panel_size + 4 * margin
    height = header + 3 * panel_size + 4 * margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for column, title in enumerate(("Generated target", "Bootstrap", "Guided")):
        x = row_label + margin + column * (panel_size + margin) + panel_size // 2
        draw.text((x, header // 2), title, fill="black", font=font, anchor="mm")
    for row_index, (species, images) in enumerate(zip(SPECIES, rows)):
        y = header + margin + row_index * (panel_size + margin)
        draw.text((margin, y + panel_size // 2), species.title(), fill="black", font=font, anchor="lm")
        for column, path in enumerate(images):
            with Image.open(io.BytesIO(image_bytes[path])) as image:
                thumb = ImageOps.pad(image.convert("RGB"), (panel_size, panel_size),
                                     method=Image.Resampling.LANCZOS, color="white")
            canvas.paste(thumb, (row_label + margin + column * (panel_size + margin), y))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    provenance_path = output.with_suffix(".json")
    provenance_temporary = provenance_path.with_name(provenance_path.name + ".tmp")
    try:
        canvas.save(temporary, format="JPEG", quality=95, subsampling=0, optimize=False)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        provenance = {"schema_version": 1, "image": {"file_name": output.name, "sha256": digest},
                      "render": {"panel_size": panel_size, "dimensions": [width, height],
                                 "species": list(SPECIES), "columns": ["generated target", "bootstrap", "guided"]},
                      "sources": sources}
        provenance_temporary.write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
        temporary.replace(output)
        provenance_temporary.replace(provenance_path)
    finally:
        temporary.unlink(missing_ok=True)
        provenance_temporary.unlink(missing_ok=True)
    return {"output": str(output), "dimensions": [width, height], "species": list(SPECIES),
            "columns": ["generated target", "bootstrap", "guided"],
            "sha256": digest, "provenance": str(provenance_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--panel-size", type=int, default=320)
    args = parser.parse_args()
    output = args.output or args.root / "docs/figures/gallery-comparison.jpg"
    print(json.dumps(render_comparison(args.root, output, panel_size=args.panel_size), indent=2))


if __name__ == "__main__":
    main()
