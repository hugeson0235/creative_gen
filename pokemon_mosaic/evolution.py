"""Image-free, cached PokéAPI metadata and branch-aware ancestry."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.request


API = "https://pokeapi.co/api/v2/"


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def predecessor_path(catalog: dict, species: str) -> list[str]:
    """Return target→base ancestry, rejecting incomplete or cyclic catalogs."""
    rows = {row["name"]: row for row in catalog["species"]}
    result = []
    current = species.strip().lower().replace(" ", "-")
    while current:
        if current not in rows:
            raise ValueError(f"Unknown species or missing predecessor: {current}")
        if current in result:
            raise ValueError(f"Evolution cycle at {current}")
        result.append(current)
        current = rows[current].get("predecessor")
    return result


def _tree_parents(chains: list[dict]) -> dict[str, str | None]:
    parents: dict[str, str | None] = {}

    def visit(node: dict, parent: str | None = None) -> None:
        name = node["species"]["name"]
        if name in parents and parents[name] != parent:
            raise ValueError(f"Conflicting evolution predecessors for {name}")
        parents[name] = parent
        for child in node.get("evolves_to", []):
            visit(child, name)

    for chain in chains:
        visit(chain["chain"])
    return parents


def build_catalog(species_records: list[dict], chains: list[dict], types: dict[str, list[str]]) -> dict:
    """Convert PokéAPI payloads; each entry's evolution_chain is base→self."""
    parents = _tree_parents(chains)
    entries = []
    for record in sorted(species_records, key=lambda row: row["id"]):
        name = record["name"]
        if name not in parents:
            raise ValueError(f"Missing evolution chain for {name}")
        display = next((item["name"] for item in record.get("names", [])
                        if item["language"]["name"] == "en"), name.replace("-", " ").title())
        entries.append({"id": record["id"], "name": name, "display_name": display,
                        "types": types.get(name, []), "predecessor": parents[name]})
    catalog = {"schema_version": 1, "species": entries, "gallery": []}
    for entry in entries:
        entry["evolution_chain"] = list(reversed(predecessor_path(catalog, entry["name"])))
    return catalog


def _api_json(resource: str, cache: Path) -> dict:
    url = resource if resource.startswith(API) else API + resource.lstrip("/")
    if not url.startswith(API) or ".." in url:
        raise ValueError("Only official PokéAPI metadata URLs are accepted")
    relative = url[len(API):].strip("/")
    cached = cache / (relative.replace("/", "-") + ".json")
    if cached.exists():
        return json.loads(cached.read_text())
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PokemonMosaic/1.0 (image-free metadata cache)"})
            with urllib.request.urlopen(request, timeout=30) as response:
                value = json.load(response)
            _write_json(cached, value)
            return value
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def fetch_catalog(output: Path, *, max_species: int = 151, workers: int = 8) -> dict:
    """Fetch Kanto species plus non-Kanto ancestors, caching JSON only.

    Network failures propagate; cached responses make interrupted runs resumable.
    Existing gallery entries are preserved when updating a catalog.
    """
    output = Path(output)
    if not 1 <= max_species <= 1025 or not 1 <= workers <= 32:
        raise ValueError("Invalid catalog coverage or concurrency")
    cache = output.parent / ".pokeapi-cache"
    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(executor.map(lambda i: _api_json(f"pokemon-species/{i}/", cache), range(1, max_species + 1)))
        chain_urls = sorted({row["evolution_chain"]["url"] for row in records})
        chains = list(executor.map(lambda url: _api_json(url, cache), chain_urls))
        parents = _tree_parents(chains)
        needed = {row["name"] for row in records}
        for name in list(needed):
            current = parents[name]
            while current:
                needed.add(current)
                current = parents[current]
        additional = needed - {row["name"] for row in records}
        records.extend(executor.map(lambda name: _api_json(f"pokemon-species/{name}/", cache), sorted(additional)))

        def pokemon_for(record: dict) -> dict:
            variants = record.get("varieties", [])
            default = next((item["pokemon"]["url"] for item in variants if item["is_default"]),
                           f"pokemon/{record['name']}/")
            return _api_json(default, cache)

        pokemon = list(executor.map(pokemon_for, records))
    types = {record["name"]: [item["type"]["name"] for item in sorted(details["types"], key=lambda item: item["slot"])]
             for record, details in zip(records, pokemon)}
    catalog = build_catalog(records, chains, types)
    catalog["source"] = {"name": "PokéAPI", "url": API, "images_downloaded": False,
                         "cache": cache.name}
    catalog["coverage"] = {"requested_ids": [1, max_species], "species_count": len(records),
                           "additional_ancestors": sorted(additional), "complete_for_requested_ids": True}
    if output.exists():
        catalog["gallery"] = json.loads(output.read_text()).get("gallery", [])
    _write_json(output, catalog)
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/catalog.json"))
    parser.add_argument("--max-species", type=int, default=151)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    catalog = fetch_catalog(args.output, max_species=args.max_species, workers=args.workers)
    print(json.dumps(catalog["coverage"], indent=2))


if __name__ == "__main__":
    main()
