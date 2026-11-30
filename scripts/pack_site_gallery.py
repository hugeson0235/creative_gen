"""Pack a static gallery losslessly for hosting under an expanded archive limit."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile


BLOCK_SIZE = 4
TILE_COUNT = BLOCK_SIZE ** 2
CATALOG = Path("data/catalog.json")


def write_gzip(dest, content):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
    if gzip.decompress(dest.read_bytes()) != content:
        raise ValueError(f"Packed content differs from its source: {dest}")


def pack_manifest(source, staged, entry, replaced):
    relative = Path("data") / entry["manifest"]
    data = (source / relative).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if entry.get("manifest_sha256", digest) != digest:
        raise ValueError(f"Manifest differs from the gallery catalog: {relative}")
    manifest = json.loads(data)
    blocks = defaultdict(lambda: [b""] * TILE_COUNT)
    for node in manifest["nodes"].values():
        for tile in node["tiles"]:
            row, col = tile["row"], tile["col"]
            image = relative.parent / tile["image"]
            if image.name != f"{row}_{col}.avif" or image.parent.name != "tiles":
                raise ValueError(f"Expected a native AVIF tile at row {row}, column {col}: {image}")
            block_row, inner_row = divmod(row, BLOCK_SIZE)
            block_col, inner_col = divmod(col, BLOCK_SIZE)
            pack = image.parent.parent / "packs" / f"{block_row}_{block_col}.bin"
            slot = inner_row * BLOCK_SIZE + inner_col
            content = (source / image).read_bytes()
            if hashlib.sha256(content).hexdigest() != tile["image_sha256"]:
                raise ValueError(f"Tile differs from its gallery manifest: {image}")
            if blocks[pack][slot] or image in replaced:
                raise ValueError(f"Duplicate tile in the gallery: {image}")
            blocks[pack][slot] = content
            replaced.add(image)
    for pack, images in blocks.items():
        header = struct.pack(f"<{TILE_COUNT}I", *(len(image) for image in images))
        write_gzip(staged / pack, header + b"".join(images))
    write_gzip(staged / relative.with_suffix(".bin"), data)
    replaced.add(relative)
    entry["manifest"] = str(Path(entry["manifest"]).with_suffix(".bin"))
    entry["manifest_encoding"] = "gzip"
    entry["manifest_sha256"] = digest
    entry["tile_pack_size"] = BLOCK_SIZE
    return len(blocks)


def pack_gallery(source, output):
    if output.exists() or source in output.parents:
        raise ValueError("Output must be a new directory outside the input gallery")
    catalog = json.loads((source / CATALOG).read_bytes())
    if any("tile_pack_size" in entry for entry in catalog["gallery"]):
        raise ValueError("Input gallery already uses tile packs")
    replaced = {CATALOG}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".gallery-") as temporary:
        staged = Path(temporary) / output.name
        packs = sum(pack_manifest(source, staged, entry, replaced) for entry in catalog["gallery"])
        for path in source.rglob("*"):
            if path.is_file() and (relative := path.relative_to(source)) not in replaced:
                destination = staged / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
        (staged / CATALOG).write_text(
            json.dumps(catalog, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        staged.rename(output)
    return {"pairs": len(catalog["gallery"]), "tile_packs": packs,
            "tiles": len(replaced) - 1 - len(catalog["gallery"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(pack_gallery(args.dist.resolve(), args.output.resolve())))


if __name__ == "__main__":
    main()
