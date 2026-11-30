"""Independently decode and bind every native image and reviewed tile."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from supervise import CONTROLS, ROOT, WORK, Queue, digest, read, require, write_json


def review(run, image, record_info, stage, path):
    receipt = read(path)
    for key in ("species", "tile_species", "mosaic_sha256", "target_sha256"):
        require(receipt[key] == run[key], f"Wrong review {key}: {path}")
    require(receipt["run_sha256"] == record_info["run_sha256"] and receipt["adapter_sha256"] == run["adapter"]["sha256"],
            f"Review fingerprint mismatch: {path}")
    require(Path(receipt["run"]) == Path(record_info["record"]), f"Review run path mismatch: {path}")
    row, col = receipt[f"{stage}_tile"]
    require(type(row) is type(col) is int and 0 <= row < 16 and 0 <= col < 16, f"Invalid review coordinate: {path}")
    selected = Path(receipt[f"{stage}_crop"])
    require(digest(selected) == receipt[f"{stage}_crop_sha256"], f"Review crop changed: {path}")
    box = (col * 512, row * 512, (col + 1) * 512, (row + 1) * 512)
    pixels = image.crop(box).tobytes()
    with Image.open(selected) as crop:
        require((crop.size, crop.mode, crop.tobytes()) == ((512, 512), "RGB", pixels), f"Review crop differs from source: {path}")
    require(hashlib.sha256(pixels).hexdigest() == receipt[f"{stage}_crop_rgb_sha256"], f"Review RGB fingerprint changed: {path}")
    return [row, col], pixels


def verify(work, native_only):
    state = read(work / "state.json")
    require(state["status"] == "complete" and state["active"] is None, "Rendering is not complete")
    output = Path(state["output_root"])
    recursive_family = state.get("recursive_family")
    recursive_families = state.get("recursive_families")
    checkpoint = ROOT / state["adapter"]["path"]
    full = state["adapter"].get("kind") == "full_unet_checkpoint"
    queue = Queue(None if full else checkpoint, output, work, recursive_family=recursive_family,
                  recursive_families=recursive_families, full_model=checkpoint if full else None)
    require(all(state[key] == value for key, value in queue.identity.items()), "Queue identity changed")
    roots = {item["key"]: item for item in state["completed_roots"]}
    children = {item["key"].split("-child-", 1)[0]: item for item in state["completed_children"]}
    require(len(state["completed_roots"]) == len(roots) == len(state["completed_children"]) == len(children) == 12
            and set(roots) == set(children) == set(queue.families), "Expected one outer and one nested output per family")
    base_records = state.get("completed_grandchildren", [])
    base_nodes = {item["key"].split("-child-", 1)[0]: item for item in base_records}
    require(len(base_records) == len(base_nodes) and set(base_nodes) == set(queue.cycle_families()),
            "Expected one base output for each recursive family")
    families = []
    schedule = None
    for family in queue.families:
        outer, inner = roots[family], children[family]
        review_dir = work / "reviews" / family
        require(outer == queue.record(family, family), f"Outer run record changed: {family}")
        root_run = read(outer["record"])
        with Image.open(root_run["mosaic"]) as image:
            image.load()
            parent, parent_pixels = review(root_run, image, outer, "parent", review_dir / "selected-parent.json")
        require(inner["key"] == f"{family}-child-{parent[0]}-{parent[1]}"
                and inner == queue.record(inner["key"], family, parent), f"Nested run record changed: {family}")
        child_run = read(inner["record"])
        require(root_run["schedule_proof"] == child_run["schedule_proof"], f"Schedule changed within {family}")
        schedule = schedule or root_run["schedule_proof"]
        require(root_run["schedule_proof"] == schedule, f"Schedule changed across families: {family}")
        with Image.open(child_run["target"]) as target:
            require((target.size, target.mode, target.tobytes()) == ((512, 512), "RGB", parent_pixels), f"Child target is not the reviewed tile: {family}")
        sample_path = review_dir / "selected-sample.json"
        with Image.open(child_run["mosaic"]) as image:
            image.load()
            if not native_only or family in base_nodes:
                sample, sample_pixels = review(child_run, image, inner, "sample", sample_path)
        facts = {
            "species": family, "stages": [family, root_run["tile_species"], child_run["tile_species"]],
            "parent_tile": parent, "parent_pixels_match": True,
            "parent_review_sha256": digest(review_dir / "selected-parent.json"), "outer": outer, "nested": inner,
        }
        if not native_only:
            facts.update(sample_tile=sample, sample_pixels_match=True, sample_review_sha256=digest(sample_path))
        if family in base_nodes:
            base = base_nodes[family]
            expected_key = f"{inner['key']}-child-{sample[0]}-{sample[1]}"
            require(base["key"] == expected_key and base == queue.record(expected_key, family, parent, sample_path),
                    f"Base mosaic run record changed: {family}")
            base_run = read(base["record"])
            require(base_run["schedule_proof"] == schedule and base_run["tile_species"] == family,
                    f"Sampler or cycle species changed within {family}")
            with Image.open(base_run["target"]) as target:
                require((target.size, target.mode, target.tobytes()) == ((512, 512), "RGB", sample_pixels),
                        f"Base target is not the reviewed tile: {family}")
            facts.update(base_mosaic=base, base_target_tile=sample, base_target_pixels_match=True,
                         base_target_review_sha256=digest(sample_path), repeat_species=family)
            with Image.open(base_run["mosaic"]) as image:
                image.load()
                if not native_only:
                    repeat_path = review_dir / "selected-repeat.json"
                    repeat, _ = review(base_run, image, base, "repeat", repeat_path)
                    facts.update(repeat_tile=repeat, repeat_pixels_match=True, repeat_review_sha256=digest(repeat_path))
        families.append(facts)
    native_nodes = len(roots) + len(children) + len(base_nodes)
    verified = {
        "verified": True, "native_nodes": native_nodes, "native_tiles": native_nodes * 256, "grid": [16, 16],
        "adapter": state["adapter"], "parameters": CONTROLS, "schedule": schedule,
        "verified_sample_reviews": 0 if native_only else 12, "families": families,
    }
    if recursive_family:
        verified.update(recursive_family=recursive_family, verified_repeat_reviews=0 if native_only else len(base_nodes))
    if recursive_families:
        verified.update(recursive_families=recursive_families, verified_repeat_reviews=0 if native_only else len(base_nodes))
    results = work / ("native-verification.json" if native_only else "generation-verification.json")
    write_json(results, verified)
    print(json.dumps({"report": str(results), "sha256": digest(results), "verified": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--native-only", action="store_true", help="Verify rendered geometry and parent reviews before the sample review is complete")
    options = parser.parse_args()
    verify(options.work_root.resolve(), options.native_only)
