import gzip
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from scripts.repack_legacy_gen1 import encode_tile, main, repack


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pack(path):
    raw = gzip.decompress(path.read_bytes())
    lengths = struct.unpack_from("<16I", raw)
    tiles = []
    offset = 64
    for length in lengths:
        tiles.append(raw[offset:offset + length])
        offset += length
    assert offset == len(raw)
    return tiles


def site_fixture(tmp_path):
    source = tmp_path / "source"
    native = tmp_path / "native"
    family = Path("gallery/charizard/guided")
    base = source / "data" / family
    subject = Image.fromarray(np.random.default_rng(442).integers(0, 256, (512, 512, 3), dtype=np.uint8))
    png, avif = io.BytesIO(), io.BytesIO()
    subject.save(png, format="PNG")
    subject.save(avif, format="AVIF", quality=30)
    raw_png, raw_avif = png.getvalue(), avif.getvalue()
    node_data = {}
    for node in ("root", "child"):
        node_dir = base / "nodes" / node
        (node_dir / "packs").mkdir(parents=True)
        (node_dir / "preview.avif").write_bytes(raw_avif)
        (node_dir / "target.avif").write_bytes(raw_avif)
        (node_dir / "packs" / "0_0.bin").write_bytes(gzip.compress(
            struct.pack("<16I", *([len(raw_avif)] * 16)) + raw_avif * 16, mtime=0
        ))
        tiles = []
        for row in range(4):
            for col in range(4):
                relative = Path("nodes") / node / "tiles" / f"{row}_{col}.avif"
                original = native / "charizard" / "guided" / relative.with_suffix(".png")
                original.parent.mkdir(parents=True, exist_ok=True)
                original.write_bytes(raw_png)
                tiles.append({
                    "row": row, "col": col, "image": relative.as_posix(),
                    "child_id": "child" if node == "root" and row == col == 0 else None,
                    "source_image_sha256": digest(raw_png), "image_sha256": digest(raw_avif),
                })
        node_data[node] = {"id": node, "grid": 4, "tiles": tiles}
    manifest = {"schema_version": 1, "root_id": "root", "species": "charizard", "method": "guided",
                "nodes": node_data, "config": {"tile_size": 512}, "complete": True}
    raw_manifest = json.dumps(manifest, separators=(",", ":")).encode()
    (base / "manifest.bin").write_bytes(gzip.compress(raw_manifest, mtime=0))
    catalog = {"schema_version": 1, "gallery": [
        {"species": "charizard", "method": "guided", "manifest": (family / "manifest.bin").as_posix(),
         "manifest_sha256": digest(raw_manifest), "tile_pack_size": 4, "manifest_encoding": "gzip"},
        {"species": "charizard", "method": "photoquilt", "manifest": "gallery/charizard/photoquilt/manifest.bin"},
    ]}
    (source / "data" / "catalog.json").write_text(json.dumps(catalog))
    return source, native, family, catalog


def test_repack_preserves_links_and_targets_and_rebinds_tiles(tmp_path):
    source, native, relative, original_catalog = site_fixture(tmp_path)
    output = tmp_path / "overlay"
    receipt = repack(source, native, output, quality=12, speed=6, workers=2)
    old_base, new_base = source / "data" / relative, output / "data" / relative
    old_pack = read_pack(old_base / "nodes/root/packs/0_0.bin")
    new_pack = read_pack(new_base / "nodes/root/packs/0_0.bin")
    assert new_pack[0] == old_pack[0]
    assert len(new_pack[1]) < len(old_pack[1])
    for node in ("root", "child"):
        for asset in ("preview.avif", "target.avif"):
            assert (new_base / "nodes" / node / asset).read_bytes() == (old_base / "nodes" / node / asset).read_bytes()
    catalog = json.loads((output / "data" / "catalog.json").read_bytes())
    manifest_bytes = gzip.decompress((new_base / "manifest.bin").read_bytes())
    manifest = json.loads(manifest_bytes)
    assert catalog["gallery"][0]["manifest_sha256"] == digest(manifest_bytes)
    assert catalog["gallery"][1] == original_catalog["gallery"][1]
    assert manifest["nodes"]["root"]["tiles"][0]["child_id"] == "child"
    assert [t["image_sha256"] for t in manifest["nodes"]["root"]["tiles"]] == [digest(p) for p in new_pack]
    assert receipt["linked_tiles_preserved"] == 1
    assert receipt["tiles_reencoded"] == 31
    assert receipt["output_pack_bytes"] < receipt["input_pack_bytes"]
    assert json.loads((source / "data" / "catalog.json").read_bytes()) == original_catalog


def test_repack_rejects_corrupt_native_png_without_publishing(tmp_path):
    source, native, _, _ = site_fixture(tmp_path)
    (native / "charizard/guided/nodes/root/tiles/0_0.png").write_bytes(b"corrupted source")
    output = tmp_path / "overlay"
    with pytest.raises(ValueError, match="Native PNG hash"):
        repack(source, native, output, quality=12, speed=6, workers=1)
    assert not output.exists()


def test_resized_repack_keeps_linked_tiles_exactly_native_size(tmp_path):
    source, native, relative, _ = site_fixture(tmp_path)
    output = tmp_path / "overlay"
    receipt = repack(source, native, output, quality=6, speed=6, workers=2, tile_size=320)
    old_pack = read_pack(source / "data" / relative / "nodes/root/packs/0_0.bin")
    new_pack = read_pack(output / "data" / relative / "nodes/root/packs/0_0.bin")
    assert receipt["encoder"]["tile_size"] == 320
    assert new_pack[0] == old_pack[0]
    with Image.open(io.BytesIO(new_pack[0])) as linked, Image.open(io.BytesIO(new_pack[1])) as ordinary:
        assert linked.size == (512, 512)
        assert ordinary.size == (320, 320)


def test_resized_repack_keeps_smaller_ordinary_original_at_native_dimensions(tmp_path):
    source, native, relative, _ = site_fixture(tmp_path)
    manifest = json.loads(gzip.decompress((source / "data" / relative / "manifest.bin").read_bytes()))
    cell = manifest["nodes"]["root"]["tiles"][1]
    native_tile = native / "charizard/guided/nodes/root/tiles/0_1.png"
    low_quality = io.BytesIO()
    with Image.open(native_tile) as image:
        image.save(low_quality, format="AVIF", quality=1)
    original = low_quality.getvalue()
    updated, result = encode_tile(native_tile, dict(cell, image_sha256=digest(original)), original,
                                  quality=100, speed=6, tile_size=320)
    assert updated == original
    assert result == "smaller_original_tiles_preserved"
    with Image.open(io.BytesIO(updated)) as image:
        assert image.size == (512, 512)


def test_repack_reports_distinct_cli_status_for_over_budget_overlay(tmp_path, monkeypatch, capsys):
    source, native, _, _ = site_fixture(tmp_path)
    output = tmp_path / "overlay"
    monkeypatch.setattr("sys.argv", ["repack_legacy_gen1", "--source", str(source), "--native-root", str(native),
                                    "--output", str(output), "--workers", "1", "--max-pack-bytes", "1"])
    with pytest.raises(SystemExit) as status:
        main()
    assert status.value.code == 3
    assert "Tile packs use" in capsys.readouterr().err
    assert not output.exists()
