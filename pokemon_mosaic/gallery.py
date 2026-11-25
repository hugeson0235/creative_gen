"""Stage only generated, manifest-referenced visual assets for static hosting."""

import argparse
import copy
import json
import re
import shutil
import tempfile
from pathlib import Path

from .core import atomic_json


def _visual_path(root: Path, relative: str) -> Path:
    if (not isinstance(relative, str) or Path(relative).is_absolute()
            or ".." in Path(relative).parts):
        raise ValueError("Artifact paths must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() not in {".png", ".webp", ".jpg", ".jpeg"} or not path.is_file():
        raise ValueError(f"Missing or unsafe generated visual asset: {relative}")
    return path


def _assets(manifest: dict) -> set[str]:
    assets = set()
    nodes = manifest["nodes"]
    if manifest["root_id"] not in nodes:
        raise ValueError("Manifest has no root node")
    for node in nodes.values():
        for key in ["preview", "target", "mosaic"]:
            if node.get(key):
                assets.add(node[key])
        for tile in node.get("tiles", []):
            assets.add(tile["image"])
            if tile.get("child_id") and tile["child_id"] not in nodes:
                raise ValueError("Manifest refers to a missing child")
        for level in (node.get("pyramid") or {}).get("levels", []):
            for x in range(level["columns"]):
                for y in range(level["rows"]):
                    assets.add(level["path_template"].replace("{x}", str(x)).replace("{y}", str(y)))
    if not assets:
        raise ValueError("Manifest contains no visual assets")
    return assets


def stage_gallery(catalog: dict, runs: list[Path], output: Path, *, optimize: bool = False) -> dict:
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate every input before replacing the previously exported gallery.
    validated = []
    keys = set()
    for run in runs:
        run = Path(run).resolve()
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest.get("schema_version") != 1 or manifest.get("complete") is not True:
            raise ValueError(f"Run is not a completed v1 export: {run}")
        species, method = manifest["species"], manifest["method"]
        if not re.fullmatch(r"[a-z0-9-]+", species) or method not in {"bootstrap", "guided"}:
            raise ValueError("Invalid gallery species or method")
        key = (species, method)
        if key in keys:
            raise ValueError(f"Duplicate gallery entry: {key}")
        keys.add(key)
        assets = {relative: _visual_path(run, relative) for relative in _assets(manifest)}
        validated.append((manifest, assets))
    if output.exists() and any(output.iterdir()) and not (output / ".generated-gallery").is_file():
        raise ValueError("Refusing to replace a directory not owned by gallery staging")
    temporary = Path(tempfile.mkdtemp(prefix=".gallery-", dir=output.parent))
    try:
        result = copy.deepcopy(catalog)
        result["schema_version"] = 1
        result["gallery"] = []
        for manifest, assets in validated:
            relative_root = Path("gallery") / manifest["species"] / manifest["method"]
            directory = temporary / relative_root
            directory.mkdir(parents=True, exist_ok=True)
            public = copy.deepcopy(manifest)
            replacements = {}
            if optimize:
                for node in public["nodes"].values():
                    # The viewer loads native tiles on zoom; it needs neither
                    # a duplicate full PNG canvas nor a second image pyramid.
                    node["mosaic"] = node["preview"]
                    node["pyramid"] = None
                    node["source_asset_sha256"] = node.pop("asset_sha256", {})
                    for tile in node.get("tiles", []):
                        original = tile["image"]
                        tile["image"] = str(Path(original).with_suffix(".webp"))
                        replacements[tile["image"]] = original
                        tile["source_image_sha256"] = tile.pop("image_sha256", None)
            for relative in _assets(public):
                source = assets[replacements.get(relative, relative)]
                target = directory / relative
                if not target.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("Visual asset destination escapes the gallery")
                target.parent.mkdir(parents=True, exist_ok=True)
                if relative in replacements:
                    from PIL import Image
                    with Image.open(source) as image:
                        image.convert("RGB").save(target, format="WEBP", quality=95, method=4)
                else:
                    shutil.copy2(source, target)
            for node in public["nodes"].values():
                node.pop("anchor", None)
                for tile in node.get("tiles", []):
                    tile.pop("latent", None)
                    tile.pop("checkpoint_sha256", None)
                    if optimize:
                        from .core import file_sha256
                        tile["image_sha256"] = file_sha256(directory / tile["image"])
            atomic_json(directory / "manifest.json", public)
            root = manifest["nodes"][manifest["root_id"]]
            result["gallery"].append({"species": manifest["species"], "method": manifest["method"], "manifest": (relative_root / "manifest.json").as_posix(), "preview": (relative_root / root["preview"]).as_posix()})
        atomic_json(temporary / "catalog.json", result)
        (temporary / ".generated-gallery").write_text("Generated by pokemon_mosaic.gallery; contains no training images or model weights.\n")
        if output.exists():
            shutil.rmtree(output)
        temporary.rename(output)
        return result
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.json"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("web/dist/data"))
    parser.add_argument("--lossless", action="store_true", help="Retain full PNG canvases and pyramids; default serves WebP native tiles")
    args = parser.parse_args()
    result = stage_gallery(json.loads(args.catalog.read_text()), args.runs, args.output, optimize=not args.lossless)
    print(json.dumps({"output": str(args.output), "species": len(result.get("species", [])), "gallery_entries": len(result["gallery"])}))


if __name__ == "__main__":
    main()
