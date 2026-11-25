"""Generate the six starter mosaics sequentially, with progress heartbeats."""
import json
import subprocess
import sys
import time
from pathlib import Path


root = Path(__file__).resolve().parents[1]
logs = root / "runs/gallery-v1"
logs.mkdir(parents=True, exist_ok=True)
completed = []
for species in ["charizard", "venusaur", "blastoise"]:
    for method in ["bootstrap", "guided"]:
        output = root / "artifacts/gallery-v1" / species / method
        command = [sys.executable, "-m", "pokemon_mosaic.generate", "--species", species,
                   "--method", method, "--adapter", "models/pokemon-starters", "--output", str(output),
                   "--catalog", "data/catalog.json", "--grid", "8", "--child-grid", "4",
                   "--steps", "30", "--tile-size", "512", "--strength", "0.65",
                   "--expansion-fraction", "0.03125", "--max-nodes", "3",
                   "--guidance-weight", "2", "--guidance-steps", "8"]
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get("complete"):
            manifest = json.loads(manifest_path.read_text())
            completed.append({"species": species, "method": method, "output": str(output), "metrics": manifest["metrics"]})
            print("ALREADY COMPLETE", species, method, flush=True)
            continue
        started = time.time()
        active = {"species": species, "method": method, "started": started}
        (logs / "progress.json").write_text(json.dumps({"active": active, "completed": completed}, indent=2))
        print("START/RESUME", species, method, flush=True)
        with (logs / f"{species}-{method}.log").open("a", buffering=1) as log:
            process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        code = process.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        tiles = len(list(output.glob("nodes/*/tiles/*.png")))
                        print("PROGRESS", species, method, f"{tiles}/96 tiles", f"{time.time()-started:.0f}s", flush=True)
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if code:
            print((logs / f"{species}-{method}.log").read_text()[-5000:], flush=True)
            raise SystemExit(code)
        manifest = json.loads(manifest_path.read_text())
        completed.append({"species": species, "method": method, "output": str(output), "metrics": manifest["metrics"]})
        (logs / "progress.json").write_text(json.dumps({"active": None, "completed": completed}, indent=2))
        print("COMPLETE", species, method, f"{time.time()-started:.1f}s", flush=True)
print("All six gallery runs complete", flush=True)
