"""Pack independent PhotoQuilt renders as one navigable evolution cycle."""

from __future__ import annotations
import argparse, copy, gzip, hashlib, json, shutil, struct, sys, tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from pokemon_mosaic.core import file_sha256
from pokemon_mosaic.web_export import OPTIONS, _json, _sha, _publish_directory
from scripts.export_photoquilt import stage_node, read_png, encode_avif
from scripts.stage_photoquilt_cycles import (
    install_cycle,
    load_manifest,
    verify_packed_node,
)
from scripts.check_photoquilt_gen1 import cycle_nodes

METHOD = "photoquilt"
GRID = 16
SIZE = 512


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def resolve(base, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def bound(path):
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
    }


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Unexpected pack symlink")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = file_sha256(path)
    return result


def prepare(family, catalog_path, plan_path, run_paths, links_path, quality, speed):
    catalog = read(catalog_path)
    plan = read(plan_path)
    species = {r["name"]: r for r in catalog["species"]}
    line = plan["paths"][family]
    require(
        len(line) in (2, 3)
        and line[-1] == family
        and [species[n]["predecessor"] for n in line] == [None, *line[:-1]],
        "Invalid planned evolution family",
    )
    require(
        len(run_paths) == len(line),
        "Pass one ordered --run for each stage, terminal first",
    )
    if links_path:
        raw = read(links_path)
        links = raw["links"] if isinstance(raw, dict) else raw
    else:
        links = [[0, 0] for _ in line]
    require(
        len(links) == len(line)
        and all(
            isinstance(x, list)
            and len(x) == 2
            and all(type(v) is int and 0 <= v < 16 for v in x)
            for x in links
        ),
        "Expected one in-grid link coordinate per node including repeat",
    )
    plan_sha = file_sha256(plan_path)
    records = []
    portraits = {}
    model = None
    for depth, path in enumerate(run_paths):
        run = read(path)
        name = line[-1 - depth]
        tile_name = line[(len(line) - 2 - depth) % len(line)]
        portrait = plan["portrait_targets"][name]
        require(
            (run["species"], run["tile_species"]) == (name, tile_name),
            "Native species order differs from planned cycle",
        )
        require(
            run.get("portrait_target") == portrait
            and run.get("gen1_plan_sha256") == plan_sha,
            "Native run does not bind this exact portrait plan",
        )
        require(
            run["tile_size"] == 512
            and run.get("parameters", {}).get("tile_overlap", 0) == 0,
            "Expected non-overlapping native512 tiles",
        )
        require(
            isinstance(run.get("command"), list)
            and run["command"]
            and len(run["upstream_commit"]) == 40,
            "Missing native execution provenance",
        )
        adapter = run["adapter"]
        require(
            adapter.get("kind") == "full_unet_checkpoint"
            and adapter.get("cumulative_steps") == 100000,
            "Expected completed100000-step full model",
        )
        if model is None:
            model = adapter["sha256"]
        require(adapter["sha256"] == model, "A family cannot mix model weights")
        source = {k: resolve(path.parent, run[k]) for k in ("mosaic", "target")}
        portrait_path = resolve(plan_path.parent, portrait["path"])
        require(
            file_sha256(portrait_path)
            == portrait["sha256"]
            == run["target_sha256"]
            == file_sha256(source["target"]),
            "Native target differs from canonical portrait PNG",
        )
        target, _ = read_png(portrait_path, portrait["sha256"])
        require(target.size == (512, 512), "Canonical portrait must be512square")
        require(
            file_sha256(source["mosaic"]) == run["mosaic_sha256"],
            "Native mosaic SHA mismatch",
        )
        with Image.open(source["mosaic"]) as image:
            require(
                image.format == "PNG"
                and image.size == (8192, 8192)
                and image.mode == "RGB",
                "Expected completed RGB8192 mosaic",
            )
            image.verify()
        rgb = hashlib.sha256(target.tobytes()).hexdigest()
        if portrait.get("rgb_sha256"):
            require(
                rgb == portrait["rgb_sha256"], "Portrait RGB cache binding mismatch"
            )
        proof = {
            "record": copy.deepcopy(portrait),
            "png": bound(portrait_path),
            "rgb_sha256": rgb,
        }
        if portrait.get("mask_path"):
            mask = resolve(plan_path.parent, portrait["mask_path"])
            proof["mask"] = bound(mask)
            if portrait.get("mask_sha256"):
                require(
                    proof["mask"]["sha256"] == portrait["mask_sha256"],
                    "Portrait mask SHA mismatch",
                )
        portraits[name] = proof
        sanitized = copy.deepcopy(run)
        sanitized.pop("root_species", None)
        records.append((sanitized, source, file_sha256(path)))
    inputs = {
        "family": family,
        "line": line,
        "catalog": bound(catalog_path),
        "plan": bound(plan_path),
        "runs": [bound(p) for p in run_paths],
        "portraits": portraits,
        "links": links,
        "links_file": bound(links_path) if links_path else None,
        "quality": quality,
        "speed": speed,
        "helper_sha256": file_sha256(Path(__file__)),
        "exporter_sha256": file_sha256(ROOT / "scripts/export_photoquilt.py"),
        "packer_sha256": file_sha256(ROOT / "scripts/pack_site_gallery.py"),
        "installer_sha256": file_sha256(ROOT / "scripts/stage_photoquilt_cycles.py"),
    }
    return inputs, records, portraits, model


def packed_tile(pack, folder, node, coord):
    row, col = coord
    raw = gzip.decompress(
        (
            pack
            / "data"
            / folder
            / "nodes"
            / node["id"]
            / "packs"
            / f"{row // 4}_{col // 4}.bin"
        ).read_bytes()
    )
    sizes = struct.unpack_from("<16I", raw)
    slot = (row % 4) * 4 + col % 4
    offset = 64 + sum(sizes[:slot])
    return raw[offset : offset + sizes[slot]]


def verify_pack(output, inputs):
    receipt = read(output / "receipt.json")
    require(
        receipt["input_sha256"] == _sha(_json(inputs)),
        "Existing pack uses different bound inputs",
    )
    require(
        read(output / "input-bindings.json") == inputs, "Cached input bindings changed"
    )
    require(
        inventory(output / "data")
        == {str(Path(k).relative_to("data")): v for k, v in receipt["files"].items()},
        "Packed public file inventory/SHA mismatch",
    )
    require(
        inventory(output / "native-records")
        == {f"{i}.json": row["sha256"] for i, row in enumerate(inputs["runs"])},
        "Native audit record changed",
    )
    manifest = load_manifest(output / "data", receipt["entry"])
    nodes, cells = cycle_nodes(manifest, inputs["line"])
    require(
        nodes == receipt["nodes"] and cells == inputs["links"],
        "Packed graph differs from canonical links",
    )
    require(
        manifest["run_hash"] == _sha(_json(manifest["provenance"])),
        "Manifest provenance hash mismatch",
    )
    folder = Path(receipt["entry"]["manifest"]).parent
    ordered = [manifest["nodes"][nodes[name]] for name in reversed(inputs["line"])]
    for i, node in enumerate(ordered):
        verify_packed_node(output, Path("data") / folder, node)
        for kind in ("target", "preview"):
            require(
                file_sha256(output / "data" / folder / node[kind])
                == node[f"{kind}_sha256"],
                "Node display asset SHA mismatch",
            )
        tile = node["tiles"][inputs["links"][i][0] * 16 + inputs["links"][i][1]]
        destination = ordered[(i + 1) % len(ordered)]
        preview = output / "data" / folder / destination["preview"]
        with Image.open(preview) as image:
            thumbnail = image.convert("RGB").resize(
                (512, 512), Image.Resampling.LANCZOS
            )
        buffer = BytesIO()
        thumbnail.save(
            buffer,
            format="AVIF",
            quality=max(inputs["quality"], 20),
            speed=inputs["speed"],
            **OPTIONS,
        )
        encoded = packed_tile(output, folder, node, inputs["links"][i])
        require(
            encoded == buffer.getvalue(),
            "Linked fallback differs from its exact destination-preview thumbnail encoding",
        )
        require(
            tile["image_sha256"] == _sha(encoded)
            and tile["source_pixels_sha256"]
            == hashlib.sha256(thumbnail.tobytes()).hexdigest(),
            "Linked preview thumbnail binding mismatch",
        )
        require(
            tile["destination_mosaic"]
            == {
                "species": destination["species"],
                "node_id": destination["id"],
                "preview": destination["preview"],
                "preview_sha256": destination["preview_sha256"],
            },
            "Canvas link does not identify the destination mosaic preview",
        )
        with Image.open(BytesIO(encoded)) as image:
            require(
                image.format == "AVIF" and image.size == (512, 512),
                "Linked fallback AVIF dimensions invalid",
            )
            image.load()
    require(
        receipt["family"] == inputs["family"]
        and receipt["line"] == inputs["line"]
        and receipt["tiles"] == len(ordered) * 256,
        "Queue receipt fields differ",
    )
    return receipt


def pack_family(
    family, catalog_path, plan_path, run_paths, links_path, output, quality=12, speed=6
):
    inputs, records, portraits, model = prepare(
        family, catalog_path, plan_path, run_paths, links_path, quality, speed
    )
    if output.exists():
        return {**verify_pack(output, inputs), "cache_hit": True}
    require(
        not output.is_relative_to(ROOT / "web")
        and not any(
            p.is_relative_to(output) for p in [catalog_path, plan_path, *run_paths]
        ),
        "Choose output outside live checkout and input files",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=f".{family}-packing-"
    ) as temporary:
        work = Path(temporary)
        overlay = work / "overlay"
        method = overlay / "gallery" / family / METHOD
        nodes = {}
        provenances = {}
        ordered = []
        for i, record in enumerate(records):
            node_id = (
                "root"
                if i == 0
                else f"{ordered[-1]['id']}-{inputs['links'][i - 1][0]}-{inputs['links'][i - 1][1]}"
            )
            node, provenance = stage_node(
                record,
                method,
                node_id,
                tile_quality=quality,
                tile_speed=speed,
                link_tiles=(tuple(inputs["links"][i]),),
            )
            node["parent_id"] = ordered[-1]["id"] if i else None
            node["parent_tile"] = inputs["links"][i - 1] if i else None
            nodes[node_id] = node
            provenances[node_id] = provenance
            ordered.append(node)
        for i, node in enumerate(ordered):
            destination = ordered[(i + 1) % len(ordered)]
            row, col = inputs["links"][i]
            tile = node["tiles"][row * 16 + col]
            with Image.open(method / destination["preview"]) as image:
                thumbnail = image.convert("RGB").resize(
                    (512, 512), Image.Resampling.LANCZOS
                )
            tile["generated_source_pixels_sha256"] = tile["source_pixels_sha256"]
            tile["source_pixels_sha256"] = hashlib.sha256(
                thumbnail.tobytes()
            ).hexdigest()
            tile["source_kind"] = "destination_mosaic_preview_thumbnail"
            tile["destination_mosaic"] = {
                "species": destination["species"],
                "node_id": destination["id"],
                "preview": destination["preview"],
                "preview_sha256": destination["preview_sha256"],
            }
            if i < len(ordered) - 1:
                tile["child_id"] = destination["id"]
            image_path = method / tile["image"]
            image_path.unlink()
            tile["image_sha256"] = encode_avif(
                image_path, thumbnail, max(quality, 20), speed=speed
            )
            provenances[node["id"]]["display_link_tile_quality"] = max(quality, 20)
            provenances[node["id"]]["destination_mosaic_override"] = {
                "tile": [row, col],
                **tile["destination_mosaic"],
                "generated_mosaic_unchanged": True,
                "native_preview_unchanged": True,
                "canvas_uses_exact_destination_preview": True,
            }
        provenance = {
            "implementation": "https://github.com/KooroshRH/PhotoQuilt",
            **provenances["root"],
            "children": {k: v for k, v in provenances.items() if k != "root"},
            "portrait_plan_sha256": inputs["plan"]["sha256"],
            "display_link_policy": "exact destination mosaic previews in canvas; derived512 fallback thumbnails; native mosaics unchanged",
        }
        manifest = {
            "schema_version": 1,
            "species": family,
            "method": METHOD,
            "root_id": "root",
            "complete": True,
            "nodes": nodes,
            "provenance": provenance,
            "run_hash": _sha(_json(provenance)),
            "repeat": {
                "from_node": ordered[-1]["id"],
                "tile": inputs["links"][-1],
                "to_node": "root",
            },
        }
        raw = _json(manifest)
        (method / "manifest.json").write_bytes(raw)
        entry = {
            "species": family,
            "method": METHOD,
            "manifest": f"gallery/{family}/{METHOD}/manifest.json",
            "preview": f"gallery/{family}/{METHOD}/nodes/root/preview.avif",
            "manifest_sha256": _sha(raw),
        }
        project = work / "pack"
        project.mkdir()
        proof = install_cycle(project, overlay, entry, manifest)
        files = {f"data/{k}": v for k, v in inventory(project / "data").items()}
        audit = project / "native-records"
        audit.mkdir()
        for i, path in enumerate(run_paths):
            shutil.copy2(path, audit / f"{i}.json")
        (project / "input-bindings.json").write_bytes(_json(inputs))
        by_species = {node["species"]: node["id"] for node in ordered}
        views = {
            name: {"root_species": family, "node_id": node_id}
            for name, node_id in by_species.items()
            if name != family and (name != "eevee" or family == "vaporeon")
        }
        receipt = {
            "family": family,
            "line": inputs["line"],
            "plan_sha256": inputs["plan"]["sha256"],
            "model_sha256": model,
            "tiles": len(ordered) * 256,
            "files": files,
            "entry": entry,
            "nodes": by_species,
            "packs": proof,
            "input_sha256": _sha(_json(inputs)),
            "native_records": [r["sha256"] for r in inputs["runs"]],
            "portrait_targets": portraits,
            "links": inputs["links"],
            "canonical_views": views,
            "display_quality": quality,
            "display_speed": speed,
            "independent_portrait_inputs": True,
            "display_overrides_are_not_native_generated_tiles": True,
        }
        (project / "receipt.json").write_bytes(_json(receipt))
        verify_pack(project, inputs)
        # Inputs are immutable across encoding; reject concurrent changes.
        fresh = prepare(
            family, catalog_path, plan_path, run_paths, links_path, quality, speed
        )[0]
        require(fresh == inputs, "Inputs changed during packing")
        _publish_directory(project, output)
    return {**receipt, "cache_hit": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument(
        "--plan", "--cache-input", dest="plan", type=Path, required=True
    )
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--links", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", type=int, default=12, choices=range(1, 101))
    parser.add_argument("--speed", type=int, default=6, choices=range(11))
    a = parser.parse_args()
    result = pack_family(
        a.family,
        a.catalog.resolve(),
        a.plan.resolve(),
        [p.resolve() for p in a.run],
        a.links.resolve() if a.links else None,
        a.output.resolve(),
        a.quality,
        a.speed,
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("files", "portrait_targets")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
