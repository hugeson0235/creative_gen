"""Create a compact legacy comparison overlay from the pinned native PNG tiles."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import re
import shutil
import struct
import sys
from tempfile import TemporaryDirectory

from PIL import Image, features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pokemon_mosaic.web_export import OPTIONS, _absolute, _json, _publish_directory, _publish_report, _sha
from scripts.pack_site_gallery import BLOCK_SIZE, CATALOG, TILE_COUNT, write_gzip

LEGACY_METHODS = {"bootstrap", "guided"}
PACK_HEADER = struct.Struct(f"<{TILE_COUNT}I")
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
RECEIPT = "repack-receipt.json"
NATIVE_TILE_SIZE = 512
LEGACY_TILE_SIZES = (NATIVE_TILE_SIZE, 320)


class PackBudgetExceeded(ValueError):
    """The verified tile packs are larger than the requested byte budget."""


def pack_contents(path):
    content = gzip.decompress(path.read_bytes())
    if len(content) < PACK_HEADER.size:
        raise ValueError(f"Invalid tile pack header: {path}")
    lengths = PACK_HEADER.unpack_from(content)
    if not all(lengths) or PACK_HEADER.size + sum(lengths) != len(content):
        raise ValueError(f"Invalid packed tile lengths: {path}")
    offset = PACK_HEADER.size
    for length in lengths:
        yield content[offset:offset + length]
        offset += length


def verify_avif_tile(data, tile_size, native):
    with Image.open(io.BytesIO(data)) as decoded:
        decoded.load()
        if decoded.format != "AVIF" or decoded.size != (tile_size, tile_size):
            raise ValueError(f"Invalid display AVIF tile dimensions: {native}")


def encode_tile(native, tile, old, quality, speed, *, tile_size=NATIVE_TILE_SIZE):
    raw = native.read_bytes()
    if _sha(raw) != tile["source_image_sha256"]:
        raise ValueError(f"Native PNG hash mismatch: {native}")
    if _sha(old) != tile["image_sha256"]:
        raise ValueError(f"Original display AVIF hash mismatch: {native}")
    if tile.get("child_id"):
        verify_avif_tile(old, NATIVE_TILE_SIZE, native)
        return old, "linked_tiles_preserved"
    with Image.open(io.BytesIO(raw)) as original:
        if original.format != "PNG" or original.size != (NATIVE_TILE_SIZE, NATIVE_TILE_SIZE):
            raise ValueError(f"Invalid native PNG tile dimensions: {native}")
        rgb = original.convert("RGB")
    if tile_size != NATIVE_TILE_SIZE:
        rgb = rgb.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    rgb.save(encoded, format="AVIF", quality=quality, speed=speed, **OPTIONS)
    data = encoded.getvalue()
    if len(data) >= len(old):
        verify_avif_tile(old, NATIVE_TILE_SIZE, native)
        return old, "smaller_original_tiles_preserved"
    verify_avif_tile(data, tile_size, native)
    return data, "tiles_reencoded"


def repack_node(node_id, node, source_dir, native_dir, output_dir, quality, speed, tile_size):
    if not SLUG.fullmatch(node_id) or node.get("id") != node_id:
        raise ValueError(f"Invalid node id: {node_id}")
    grid = node["grid"]
    if type(grid) is not int or grid < BLOCK_SIZE or grid % BLOCK_SIZE:
        raise ValueError(f"Invalid legacy tile grid for {node_id}: {grid}")
    tiles = {}
    for cell in node["tiles"]:
        row, col = cell["row"], cell["col"]
        expected_path = f"nodes/{node_id}/tiles/{row}_{col}.avif"
        if type(row) is not int or type(col) is not int or cell["image"] != expected_path or (row, col) in tiles:
            raise ValueError(f"Invalid or duplicate legacy tile: {cell['image']}")
        tiles[row, col] = cell
    if set(tiles) != {(row, col) for row in range(grid) for col in range(grid)}:
        raise ValueError(f"Incomplete legacy tile grid for {node_id}")
    counts = dict.fromkeys(("input_pack_bytes", "output_pack_bytes", "packs", "tiles_reencoded",
                            "linked_tiles_preserved", "smaller_original_tiles_preserved"), 0)
    pack_dir = Path("nodes") / node_id / "packs"
    block_count = grid // BLOCK_SIZE
    expected_files = {f"{row}_{col}.bin" for row in range(block_count) for col in range(block_count)}
    if {path.name for path in (source_dir / pack_dir).iterdir()} != expected_files:
        raise ValueError(f"Incomplete or unexpected legacy tile packs for {node_id}")
    for block_row in range(block_count):
        for block_col in range(block_count):
            path = pack_dir / f"{block_row}_{block_col}.bin"
            old_path = source_dir / path
            old_tiles = pack_contents(old_path)
            chunks = []
            for slot, old_tile in enumerate(old_tiles):
                r, c = divmod(slot, BLOCK_SIZE)
                cell = tiles[block_row * BLOCK_SIZE + r, block_col * BLOCK_SIZE + c]
                native = native_dir / Path(cell["image"]).with_suffix(".png")
                data, result = encode_tile(native, cell, old_tile, quality, speed, tile_size=tile_size)
                chunks.append(data)
                counts[result] += 1
                cell["image_sha256"] = _sha(data)
            raw = PACK_HEADER.pack(*map(len, chunks)) + b"".join(chunks)
            new_path = output_dir / path
            write_gzip(new_path, raw)
            counts["input_pack_bytes"] += old_path.stat().st_size
            counts["output_pack_bytes"] += new_path.stat().st_size
            counts["packs"] += 1
    return counts


def repack_entry(entry, source_data, native_root, output_data, quality, speed, tile_size):
    species, method = entry["species"], entry["method"]
    relative = Path("gallery") / species / method
    manifest_path = relative / "manifest.bin"
    if (not SLUG.fullmatch(species) or entry["manifest"] != manifest_path.as_posix()
            or entry["manifest_encoding"] != "gzip" or entry["tile_pack_size"] != BLOCK_SIZE):
        raise ValueError(f"Invalid original packed legacy entry: {entry}")
    source_dir, output_dir = source_data / relative, output_data / relative
    original = gzip.decompress((source_data / manifest_path).read_bytes())
    if _sha(original) != entry["manifest_sha256"]:
        raise ValueError(f"Original manifest hash mismatch: {manifest_path}")
    manifest = json.loads(original)
    nodes = manifest["nodes"]
    if (not manifest["complete"] or manifest["species"] != species or manifest["method"] != method
            or manifest["config"]["tile_size"] != NATIVE_TILE_SIZE or manifest["root_id"] not in nodes):
        raise ValueError(f"Invalid original legacy manifest: {manifest_path}")
    if any(path.is_symlink() for path in source_dir.rglob("*")):
        raise ValueError(f"Unexpected symlink in legacy assets: {source_dir}")
    shutil.copytree(source_dir, output_dir, ignore=shutil.ignore_patterns("packs", "manifest.bin"))
    fixed_assets = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(output_dir)
            raw = path.read_bytes()
            if raw != (source_dir / rel).read_bytes():
                raise ValueError(f"Fixed legacy asset changed: {rel}")
            fixed_assets.append({"relative_path": rel.as_posix(), "sha256": _sha(raw), "bytes": len(raw)})
    counts = {}
    for node_id, node in nodes.items():
        for key, n in repack_node(node_id, node, source_dir, native_root / species / method,
                                  output_dir, quality, speed, tile_size).items():
            counts[key] = counts.get(key, 0) + n
    display = _json(manifest)
    write_gzip(output_data / manifest_path, display)
    replacement = dict(entry, manifest_sha256=_sha(display))
    receipt = {
        "species": species, "method": method, "nodes": len(nodes), "manifest": manifest_path.as_posix(),
        "original_manifest_sha256": entry["manifest_sha256"],
        "display_manifest_sha256": replacement["manifest_sha256"],
        "fixed_assets": fixed_assets, **counts,
    }
    return replacement, receipt


def repack(source, native_root, output, *, quality=12, speed=6, workers=4, tile_size=NATIVE_TILE_SIZE,
           max_pack_bytes=None, report_path=None):
    source, native_root, output = map(_absolute, (source, native_root, output))
    report_path = _absolute(report_path) if report_path is not None else None
    if output.exists() or any(output.is_relative_to(path) or path.is_relative_to(output) for path in (source, native_root)):
        raise ValueError("Output must be a new directory outside the legacy source and native root")
    if report_path is not None and (report_path.exists() or any(
            report_path.is_relative_to(path) for path in (source, native_root, output))):
        raise ValueError("Report must be a new file outside the source, native root and overlay")
    if type(quality) is not int or not 1 <= quality <= 100 or type(speed) is not int or not 0 <= speed <= 10:
        raise ValueError("Invalid AVIF quality or speed")
    if type(tile_size) is not int or tile_size not in LEGACY_TILE_SIZES:
        raise ValueError("Legacy display tiles must be 512px or 320px")
    if type(workers) is not int or workers < 1:
        raise ValueError("Workers must be a positive integer")
    if max_pack_bytes is not None and (type(max_pack_bytes) is not int or max_pack_bytes < 1):
        raise ValueError("Pack budget must be a positive integer")
    original = (source / CATALOG).read_bytes()
    catalog = json.loads(original)
    entries = [entry for entry in catalog["gallery"] if entry["method"] in LEGACY_METHODS]
    if not entries or len({(e["species"], e["method"]) for e in entries}) != len(entries):
        raise ValueError("Expected unique Guided and Bootstrapped entries")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "source_catalog_sha256": _sha(original),
              "image_input": "SHA-256-verified native PNG", "preserve_linked_tile_bytes": True,
              "encoder": {"format": "AVIF", "quality": quality, "speed": speed, "options": OPTIONS,
                          "pillow_version": Image.__version__, "libavif_version": features.version("avif")},
              "max_pack_bytes": max_pack_bytes}
    if tile_size != NATIVE_TILE_SIZE:
        report["encoder"]["tile_size"] = tile_size
    with TemporaryDirectory(dir=output.parent, prefix=".legacy-repack-") as tmp:
        staged = Path(tmp) / "overlay"
        staged_data = staged / "data"

        def process(entry):
            result = repack_entry(entry, source / "data", native_root, staged_data, quality, speed, tile_size)
            print(f"Repacked {entry['species']} {entry['method']}", file=sys.stderr, flush=True)
            return result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(process, entries))
        replacements = {(row["species"], row["method"]): row for row, _ in results}
        receipts = [receipt for _, receipt in results]
        total_keys = ("input_pack_bytes", "output_pack_bytes", "packs", "tiles_reencoded",
                      "linked_tiles_preserved", "smaller_original_tiles_preserved")
        report.update({key: sum(item[key] for item in receipts) for key in total_keys})
        report["unchanged_asset_bytes"] = sum(asset["bytes"] for item in receipts for asset in item["fixed_assets"])
        if max_pack_bytes is not None and report["output_pack_bytes"] > max_pack_bytes:
            raise PackBudgetExceeded(f"Tile packs use {report['output_pack_bytes']:,} bytes; budget is {max_pack_bytes:,}")
        if (source / CATALOG).read_bytes() != original:
            raise ValueError("Source catalog changed during the legacy repack")
        catalog["gallery"] = [replacements.get((e["species"], e["method"]), e) for e in catalog["gallery"]]
        updated = _json(catalog)
        (staged / CATALOG).write_bytes(updated)
        report.update(overlay_catalog_sha256=_sha(updated), entries=receipts)
        receipt_bytes = _json(report)
        (staged / RECEIPT).write_bytes(receipt_bytes)
        _publish_directory(staged, output)
    if report_path is not None:
        _publish_report(report_path, receipt_bytes)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path, help="Previously deployed site dist directory")
    cli.add_argument("--native-root", required=True, type=Path, help="Native comparison artifact root")
    cli.add_argument("--output", required=True, type=Path, help="New legacy asset overlay")
    cli.add_argument("--report", type=Path, help="Optional copy of the receipt outside the overlay")
    cli.add_argument("--quality", type=int, default=12)
    cli.add_argument("--speed", type=int, default=6)
    cli.add_argument("--tile-size", type=int, default=NATIVE_TILE_SIZE, choices=LEGACY_TILE_SIZES,
                     help="Ordinary legacy display tile size. Linked tiles always remain 512px.")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--max-pack-bytes", type=int)
    args = cli.parse_args()
    try:
        result = repack(args.source, args.native_root, args.output, quality=args.quality, speed=args.speed,
                        workers=args.workers, tile_size=args.tile_size, max_pack_bytes=args.max_pack_bytes,
                        report_path=args.report)
    except PackBudgetExceeded as exc:
        cli.exit(3, f"{exc}\n")
    print(json.dumps({key: value for key, value in result.items() if key != "entries"}, indent=2))


if __name__ == "__main__":
    main()
