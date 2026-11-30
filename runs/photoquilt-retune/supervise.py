"""Run a hash-bound 12-family PhotoQuilt queue, with external crop review."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from scripts.run_photoquilt import (  # noqa: E402
    RECIPE, SOURCE, UPSTREAM_COMMIT, checked_tile, prepare_base_stage, resolve_adapter, resolve_full_model,
)

LAUNCHER = ROOT / "scripts/run_photoquilt.py"
CONTROLS = {
    "width": 8192, "height": 8192, "bootstrap_size": 768, "tile_size": 512,
    "tile_overlap": 0, "steps": 50, "noise_steps": 35, "guidance_scale": 7.5,
    "tile_batch": 4, "seed": 0, "dtype": "float16", "model": "Manojb/stable-diffusion-2-1-base",
}
TIMESTEPS = list(range(981, 0, -20))
TAIL = [(step + 1, t, 256) for step, t in enumerate(TIMESTEPS[15:])]


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".new")
    temporary.write_bytes(data)
    temporary.replace(path)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def process_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[19] if fields[0] != "Z" else None


class Queue:
    def __init__(self, adapter, output, work, *, recursive_family=None, recursive_families=None, full_model=None):
        self.recipe = read(RECIPE)
        require(not (adapter and full_model), "Choose one trained checkpoint")
        if full_model:
            self.weights, provenance = resolve_full_model(full_model)
        else:
            self.weights, provenance = resolve_adapter(self.recipe, adapter)
        self.output, self.work = output, work
        self.predecessors = {item["name"]: item["predecessor"] for item in read(ROOT / self.recipe["catalog"])["species"]}
        self.families = self.recipe["species"]
        require(len(self.families) == len(set(self.families)) == 12, "Expected all twelve frozen gallery families")
        require(recursive_family is None or recursive_family in self.families, "Recursive family is not in the frozen gallery")
        self.recursive_family = recursive_family
        require(recursive_families is None or (not recursive_family and recursive_families == self.families),
                "The full recursive release must include all frozen gallery families")
        self.recursive_families = recursive_families
        require(output != work and output not in work.parents, "Output root must be separate from receipts")
        self.identity = {
            "output_root": str(output), "families": self.families, "adapter": provenance,
            "launcher_sha256": digest(LAUNCHER), "source_sha256": digest(SOURCE),
            "tiling_sha256": digest(SOURCE.parent / "tiling.py"), "recipe_sha256": digest(RECIPE),
        }
        self.state_path = work / "state.json"
        self.state = {**self.identity, "active": None, "completed_roots": [], "completed_children": []}
        if recursive_family:
            self.identity["recursive_family"] = recursive_family
            self.state.update(recursive_family=recursive_family, completed_grandchildren=[])
        if recursive_families:
            self.identity["recursive_families"] = recursive_families
            self.state.update(recursive_families=recursive_families, completed_grandchildren=[])

    def cycle_families(self):
        return getattr(self, "recursive_families", None) or ([self.recursive_family] if self.recursive_family else [])

    def update(self, status="running"):
        self.state.update(pid=os.getpid(), status=status, updated_at=utc())
        write_json(self.state_path, self.state)

    def record(self, key, root, parent=None, base_review=None):
        path = self.output / key / "run.json"
        record = read(path)
        middle = self.predecessors[root]
        species = middle if parent is not None else root
        tile_species = self.predecessors[species]
        if base_review:
            species, tile_species, expected_dir, selected_crop, details = prepare_base_stage(
                root, self.output, base_review, self.predecessors, self.identity["adapter"]["sha256"],
            )
            require(root in self.cycle_families() and path.parent == expected_dir,
                    f"Unexpected base mosaic location for {key}")
            require(all(record[field] == value for field, value in details.items()),
                    f"Reviewed base tile binding differs for {key}")
        required = (record["species"], record["tile_species"], record["tile_size"])
        require(required == (species, tile_species, 512), f"Invalid lineage or native grid for {key}")
        require(record["adapter"] == self.identity["adapter"], f"Wrong adapter for {key}")
        require(record["upstream_commit"] == UPSTREAM_COMMIT, f"Wrong upstream revision for {key}")
        for field in ("launcher_sha256", "source_sha256", "tiling_sha256"):
            require(record[field] == self.identity[field], f"Launcher or official source changed for {key}")
        require(record["resolved_parameters"] == CONTROLS, f"Official parameters differ for {key}")
        proof = record["schedule_proof"]
        if self.identity["adapter"].get("kind") == "full_unet_checkpoint":
            verified_weights = (proof.get("verified_unet_parameters", 0) > 800_000_000
                                and proof.get("verified_unet_tensors", 0) > 256
                                and "verified_adapter_tensors" not in proof)
        else:
            verified_weights = proof.get("verified_adapter_tensors") == 256
        require(proof["timesteps"] == TIMESTEPS and proof["injection_timestep"] == 681
                and verified_weights, f"Invalid sampler or trained weights proof for {key}")

        logfile = self.work / "logs" / f"{key}.log"
        steps = [(int(i), int(t), int(n)) for i, t, n in re.findall(
            r"tail step (\d+)/35 \(t=(\d+), (\d+) tiles\)", logfile.read_text()
        )]
        require(steps == TAIL, f"Official tile steps differ for {key}")
        mosaic = Path(record["mosaic"]).resolve()
        require(mosaic.is_relative_to(path.parent) and digest(mosaic) == record["mosaic_sha256"], f"Mosaic changed for {key}")
        with Image.open(mosaic) as image:
            require((image.format, image.mode, image.size) == ("PNG", "RGB", (8192, 8192)), f"Invalid mosaic for {key}")
            image.verify()
        target = Path(record["target"]).resolve()
        require(digest(target) == record["target_sha256"], f"Target changed for {key}")
        if base_review:
            require(target == path.parent / "parent-tile.png", f"Unexpected base target location for {key}")
            with Image.open(target) as patch:
                require((patch.format, patch.size, patch.mode, patch.tobytes()) == (
                    "PNG", (512, 512), "RGB", selected_crop.tobytes(),
                ), f"Base target pixels differ from the reviewed parent tile for {key}")
        elif parent is None:
            old_target = ROOT / self.recipe["output_root"] / root / "guided/nodes/root/target.png"
            require(target == old_target.resolve(), f"Root target differs for {key}")
        else:
            parent_record = read(self.output / root / "run.json")
            require((record["parent_species"], record["parent_tile"], record["parent_mosaic_sha256"]) == (
                root, list(parent), parent_record["mosaic_sha256"],
            ), f"Nested parent binding differs for {key}")
            require(target == path.parent / "parent-tile.png", f"Unexpected nested target location for {key}")
            row, col = parent
            box = (col * 512, row * 512, (col + 1) * 512, (row + 1) * 512)
            with Image.open(parent_record["mosaic"]) as outer, Image.open(target) as patch:
                require(patch.size == (512, 512) and patch.mode == "RGB" and patch.tobytes() == outer.crop(box).tobytes(),
                        f"Nested target pixels differ from the selected parent tile for {key}")
        atomic_write(self.work / "records" / f"{key}.json", path.read_bytes())
        return {"key": key, "record": str(path), "run_sha256": digest(path),
                "mosaic_sha256": record["mosaic_sha256"], "elapsed_seconds": record["elapsed_seconds"]}

    def request_review(self, root, result, stage):
        path = self.work / "reviews" / root / f"request-{stage}.json"
        run = read(result["record"])
        write_json(path, {**result, "family": root, "species": run["species"], "tile_species": run["tile_species"],
                          "mosaic": run["mosaic"], "target_sha256": run["target_sha256"],
                          "parent_tile": run.get("parent_tile"), "adapter_sha256": run["adapter"]["sha256"]})

    def selected_review(self, root, result, stage):
        path = self.work / "reviews" / root / f"selected-{stage}.json"
        if not path.exists():
            return None
        selected = read(path)
        record = Path(result["record"])
        run = read(record)
        require(Path(selected["run"]) == record and digest(record) == result["run_sha256"] == selected["run_sha256"],
                f"The {stage} review belongs to a different run: {root}")
        require(all(selected[key] == run[key] for key in ("species", "tile_species", "mosaic_sha256", "target_sha256"))
                and selected["mosaic_sha256"] == result["mosaic_sha256"]
                and selected["adapter_sha256"] == run["adapter"]["sha256"],
                f"The {stage} review does not match the recorded render: {root}")
        checked_tile(selected[f"{stage}_tile"])
        require(digest(selected[f"{stage}_crop"]) == selected[f"{stage}_crop_sha256"],
                f"The {stage} review crop changed: {root}")
        return path

    def parent_choice(self, root, outer):
        path = self.selected_review(root, outer, "parent")
        if path is None:
            return None
        selected = read(path)
        require((selected["species"], selected["tile_species"]) == (root, self.predecessors[root]),
                f"Review does not match the evolution line: {root}")
        return tuple(checked_tile(selected["parent_tile"]))

    def finish(self, root, parent, result, base_review=None):
        if base_review:
            field, stage = "completed_grandchildren", "repeat"
        elif parent is not None:
            field, stage = "completed_children", "sample"
        else:
            field, stage = "completed_roots", "parent"
        self.request_review(root, result, stage)
        self.state[field].append(result)
        self.state["active"] = None
        self.update()
        count = sum(len(self.state.get(key, [])) for key in ("completed_roots", "completed_children", "completed_grandchildren"))
        total = 2 * len(self.families) + len(self.cycle_families())
        print(f"Verified {result['key']} ({count}/{total})", flush=True)

    def launch(self, root, parent, base_review=None):
        key = root if parent is None else f"{root}-child-{parent[0]}-{parent[1]}"
        if base_review:
            review_raw = base_review.read_bytes()
            review_digest = hashlib.sha256(review_raw).hexdigest()
            row, col = checked_tile(json.loads(review_raw)["sample_tile"])
            key = f"{key}-child-{row}-{col}"
        output = self.output / key
        log = self.work / "logs" / f"{key}.log"
        require(not output.exists() and not log.exists(), f"Unexpected existing render for {key}")
        option = "--full-model" if self.identity["adapter"].get("kind") == "full_unet_checkpoint" else "--adapter"
        args = [sys.executable, "-u", str(LAUNCHER), root, option, str(self.weights), "--output-root", str(self.output)]
        if base_review:
            args.extend(["--base-review", str(base_review)])
        elif parent is not None:
            args.extend(["--parent-tile", *map(str, parent)])
        with log.open("xb") as stream:
            process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        self.state["active"] = {"key": key, "root": root, "parent": parent, "pid": process.pid,
                                "process_identity": process_identity(process.pid), "log": str(log), "started_at": utc()}
        if base_review:
            self.state["active"].update(base_review=str(base_review), base_review_sha256=review_digest)
        self.update()
        rc = process.wait()
        require(rc == 0, f"{key} exited {rc}; see {log}")
        if base_review:
            require(digest(base_review) == review_digest, f"Base selection changed during {key}")
        self.finish(root, parent, self.record(key, root, parent, base_review), base_review)

    def resume_active(self):
        active = self.state["active"]
        if active is None:
            return
        identity = active["process_identity"]
        while identity is not None and process_identity(active["pid"]) == identity:
            time.sleep(3)
        key = active["key"]
        directory = self.output / key
        if (directory / "run.json").exists():
            base_review = Path(active["base_review"]) if active.get("base_review") else None
            if base_review:
                require(digest(base_review) == active["base_review_sha256"], f"Base selection changed during {key}")
            root, parent = active["root"], active["parent"]
            self.finish(root, parent, self.record(key, root, parent, base_review), base_review)
            return
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if directory.exists():
            directory.rename(self.output / f".incomplete-{key}-{suffix}")
        log = Path(active["log"])
        if log.exists():
            log.rename(log.with_name(f"{key}.incomplete-{suffix}.log"))
        self.state["active"] = None
        self.update()

    def next_job(self):
        roots = {item["key"]: item for item in self.state["completed_roots"]}
        children = {item["key"].split("-child-", 1)[0]: item for item in self.state["completed_children"]}
        grandchildren = {item["key"].split("-child-", 1)[0]: item
                         for item in self.state.get("completed_grandchildren", [])}
        family = self.recursive_family
        if family and family not in roots:
            return "running", (family, None, None)
        if family and family not in children and (parent := self.parent_choice(family, roots[family])) is not None:
            return "running", (family, parent, None)
        for root in self.cycle_families():
            if root not in children or root in grandchildren:
                continue
            middle = children[root]
            if sample := self.selected_review(root, middle, "sample"):
                parent = tuple(checked_tile(read(middle["record"])["parent_tile"]))
                return "running", (root, parent, sample)
        for root, outer in roots.items():
            if root not in children and (parent := self.parent_choice(root, outer)) is not None:
                return "running", (root, parent, None)
        if unfinished := next((name for name in self.families if name not in roots), None):
            return "running", (unfinished, None, None)
        if len(children) != len(self.families):
            return "waiting_for_parent_review", None
        cycles = self.cycle_families()
        if cycles:
            if any(self.selected_review(root, inner, "sample") is None for root, inner in children.items()):
                return "waiting_for_sample_review", None
            if set(grandchildren) != set(cycles) or any(
                self.selected_review(root, record, "repeat") is None for root, record in grandchildren.items()
            ):
                return "waiting_for_repeat_review", None
        return "complete", None

    def run(self, resume, adopt):
        (self.work / "logs").mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            state = read(self.state_path)
            require(resume and not adopt, "Use --resume without --adopt to continue an existing queue")
            require(all(state[key] == value for key, value in self.identity.items()), "Resumed queue identity differs")
            self.state = state
        else:
            require(not resume, "No queue to resume")
            require(set(adopt) <= set(self.families), "Only completed outer runs can be adopted")
            require({entry.name for entry in self.output.iterdir()} == set(adopt), "Expected an empty output root or only explicitly adopted runs")
            for key in adopt:
                self.finish(key, None, self.record(key, key))
        self.state.setdefault("started_at", utc())
        self.state.pop("error", None)
        self.update()
        try:
            self.resume_active()
            while True:
                status, job = self.next_job()
                if job:
                    self.launch(*job)
                    continue
                self.update(status)
                if status == "complete":
                    return
                time.sleep(3)
        except (Exception, KeyboardInterrupt) as error:
            self.state["error"] = repr(error)
            self.update("failed")
            raise


def main(*, default_work=WORK, recursive_family=None):
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--adapter", type=Path)
    weights.add_argument("--full-model", type=Path)
    parser.add_argument("--all-recursive", action="store_true", help="Render a repeat loop for every line")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--work-root", type=Path, default=default_work)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adopt", action="append", default=[], metavar="FAMILY")
    parser.add_argument("--plan", action="store_true", help="Verify adapter provenance and print the plan without using the GPU")
    opts = parser.parse_args()
    all_families = read(RECIPE)["species"] if opts.all_recursive else None
    queue = Queue(opts.adapter, opts.output_root.resolve(), opts.work_root.resolve(), recursive_family=recursive_family,
                  recursive_families=all_families, full_model=opts.full_model)
    if opts.plan:
        print(json.dumps(queue.identity, indent=2))
        return
    queue.work.mkdir(parents=True, exist_ok=True)
    with (queue.work / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.run(opts.resume, opts.adopt)


if __name__ == "__main__":
    main()
