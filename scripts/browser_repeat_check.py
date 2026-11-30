"""Check a repeating PhotoQuilt evolution in Chromium."""

import argparse
from contextlib import contextmanager, nullcontext
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import posixpath
import shutil
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urljoin

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, expect, sync_playwright

from browser_check import (CANVAS_SELECTION_PROBE, assert_no_method_controls, canvas_tile_center,
                           click_canvas_tile, enter_child, gallery_manifest, read_served_document,
                           select_catalog_species, select_tile, selected_cell, species_name,
                           use_manual_zoom, validate_photoquilt_only_catalog)


def cycle_gallery(catalog, family):
    return next(entry for entry in catalog["gallery"]
                if (entry["species"], entry["method"]) == (family, "photoquilt"))


def evolution_order(catalog, family):
    chain = next(species["evolution_chain"] for species in catalog["species"] if species["name"] == family)
    assert len(chain) in (2, 3) and chain[-1] == family, f"Expected a two- or three-stage evolution path for {family}"
    return list(reversed(chain))


def json_bytes(document):
    return json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode()


@contextmanager
def synthetic_site(source, family="venusaur"):
    """Serve a temporary hardlinked copy with an artificial third level for navigation QA."""
    source = source.resolve()
    with TemporaryDirectory(prefix=".repeat-browser-fixture-", dir=source.parent) as directory:
        site = Path(directory) / "site"
        shutil.copytree(source, site, copy_function=os.link)
        data = site / "data"
        catalog_path = data / "catalog.json"
        catalog, _ = read_served_document(catalog_path.read_bytes())
        entry = cycle_gallery(catalog, family)
        base = evolution_order(catalog, family)[-1]
        manifest_path = data / entry["manifest"]
        manifest, _ = read_served_document(manifest_path.read_bytes())
        binding = catalog["generated_views"][base]["photoquilt"]
        parent = manifest["nodes"][binding["node_id"]]
        source_tile = next(tile for tile in parent["tiles"]
                           if [tile["row"], tile["col"]] == binding["tile"])
        root = manifest["nodes"][manifest["root_id"]]
        node_id = f"synthetic-{base}"
        sample = posixpath.relpath(binding["sample"], posixpath.dirname(entry["manifest"]))
        sample_hash = hashlib.sha256((data / binding["sample"]).read_bytes()).hexdigest()
        manifest["nodes"][node_id] = {
            **parent, "id": node_id, "species": base, "tile_species": root["species"],
            "parent_id": parent["id"], "parent_tile": binding["tile"],
            "preview": sample, "preview_sha256": sample_hash,
            "target": sample, "target_sha256": sample_hash,
            "tiles": [{**tile, "child_id": None} for tile in parent["tiles"]],
        }
        source_tile["child_id"] = node_id
        center = parent["grid"] // 2
        manifest["repeat"] = {"from_node": node_id, "tile": [center, center], "to_node": root["id"]}
        manifest["synthetic_browser_fixture"] = True
        catalog["generated_views"][base]["photoquilt"] = {
            "root_species": root["species"], "node_id": node_id,
        }
        raw = json_bytes(manifest)
        entry["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        if entry.get("manifest_encoding") == "gzip":
            raw = gzip.compress(raw, mtime=0)
        for path, payload in ((manifest_path, raw), (catalog_path, json_bytes(catalog))):
            path.unlink()
            path.write_bytes(payload)

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=site, **kwargs)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/"
            finally:
                server.shutdown()
                thread.join()


def repeat_path(manifest, species):
    link = manifest.get("repeat")
    assert link, f"The served PhotoQuilt {species[0]} manifest has no repeat link"
    assert link["to_node"] == manifest["root_id"]
    nodes = manifest["nodes"]
    node = nodes[link["from_node"]]
    path = [node]
    while node["parent_id"] is not None:
        node = nodes[node["parent_id"]]
        assert node not in path, "The manifest’s ancestry must remain a tree"
        path.append(node)
    path.reverse()
    assert [node["species"] for node in path] == species
    assert all(node["width"] == node["height"] and node["grid"] == 16 for node in path)
    return path, [node["parent_tile"] for node in path[1:]] + [link["tile"]]


def depth_label(depth):
    return "ROOT VIEW" if depth == 0 else f"DEPTH {depth}"


def painted_view(page, manifest_url, node, depth):
    key = [depth_label(depth), urljoin(manifest_url, node["preview"])]
    page.wait_for_function("([depth, url]) => window.repeatPaint[depth]?.[url]", arg=key)
    return page.evaluate("([depth, url]) => window.repeatPaint[depth][url]", key)


def handoff_frames(page, manifest_url, source, target, start, stop, first):
    expected = {
        'first': first, 'sourceDepth': depth_label(start), 'targetDepth': depth_label(stop),
        'sourceURL': urljoin(manifest_url, source['preview']), 'targetURL': urljoin(manifest_url, target['preview']),
    }
    frames = page.evaluate("""expected => window.repeatHandoffs.slice(expected.first).find(({previous, current}) =>
      previous.depth === expected.sourceDepth && previous.url === expected.sourceURL &&
      current.depth === expected.targetDepth && current.url === expected.targetURL
    )""", expected)
    assert frames, f'No consecutive canvas frames for depth {start} to {stop}'
    return frames['previous'], frames['current']


def crop_rectangle(view, node, cell):
    row, col = cell
    width = view["scale"] * node["width"] / node["grid"]
    height = view["scale"] * node["height"] / node["grid"]
    return (view["x"] + col * width, view["y"] + row * height, width, height)


def show_state(page, catalog, node, depth):
    name = species_name(catalog, node["species"])
    expect(page.locator("#depth-label")).to_have_text(depth_label(depth))
    expect(page.locator("#species-title")).to_have_text(name)
    expect(page.locator("#breadcrumbs [aria-current]")).to_have_text(name)
    expect(page.locator("#viewer-state")).to_be_hidden()
    if depth:
        expect(page.locator("#parent-node")).to_be_enabled()
    else:
        expect(page.locator("#parent-node")).to_be_disabled()


def select_species(page, catalog, name):
    select_catalog_species(page, name, search=species_name(catalog, name))


def check_index_bindings(page, url, catalog, family, path, manifest_url):
    direct, shared = [], []
    for depth, node in enumerate(path[1:], start=1):
        stage = node["species"]
        binding = catalog["generated_views"][stage]["photoquilt"]
        bound_family = binding["root_species"]
        target, target_depth, target_url = node, depth, manifest_url
        if bound_family == family:
            direct.append(stage)
        else:
            bound_entry = cycle_gallery(catalog, bound_family)
            target_url, bound_manifest = gallery_manifest(page, url, bound_entry)
            bound_path, _ = repeat_path(bound_manifest, evolution_order(catalog, bound_family))
            target_depth, target = next((i, item) for i, item in enumerate(bound_path) if item["species"] == stage)
            shared.append({"species": stage, "root_species": bound_family, "node_id": target["id"]})
        assert binding["node_id"] == target["id"], f"The direct {stage} record does not point to its stage mosaic"
        select_species(page, catalog, stage)
        show_state(page, catalog, target, target_depth)
        painted_view(page, target_url, target, target_depth)
    return direct, shared


def open_branch_base(page, catalog, path, cells):
    select_species(page, catalog, path[0]["species"])
    show_state(page, catalog, path[0], 0)
    for depth, node in enumerate(path[1:], start=1):
        enter_child(page, ":".join(map(str, cells[depth - 1])))
        show_state(page, catalog, node, depth)


def zoom_step(page, manifest_url, node, depth, cell, direction, control, wheel_distance):
    canvas = page.locator("#artwork")
    box = canvas.bounding_box()
    if direction == "in":
        x, y, width, height = crop_rectangle(painted_view(page, manifest_url, node, depth), node, cell)
        x, y = x + width / 2, y + height / 2
        if not (0 < x < box["width"] and 0 < y < box["height"]):
            page.locator("#fit-view").click()
            x, y, width, height = crop_rectangle(painted_view(page, manifest_url, node, depth), node, cell)
            x, y = x + width / 2, y + height / 2
            assert 0 < x < box["width"] and 0 < y < box["height"]
    else:
        x, y = box["width"] / 2, box["height"] / 2
    if control == "wheel":
        page.mouse.move(box["x"] + x, box["y"] + y)
        page.mouse.wheel(0, -wheel_distance if direction == "in" else wheel_distance)
    else:
        page.locator(f"#zoom-{direction}").click()


def traverse(page, catalog, manifest_url, path, cells, start, stop, control, *, max_steps=18, wheel_distance=190):
    direction = "in" if start < stop else "out"
    node, target = path[start % len(path)], path[stop % len(path)]
    cell = cells[min(start, stop) % len(cells)]
    selected = ":".join(map(str, cell))
    if direction == "in" and control == "button":
        if page.locator("#tile-select").count():
            select_tile(page, selected)
        else:
            tile = {"row": cell[0], "col": cell[1]}
            box = page.locator("#artwork").bounding_box()
            view = painted_view(page, manifest_url, node, start)
            x, y = canvas_tile_center(view, node, tile)
            if not (0 < x < box["width"] and 0 < y < box["height"]):
                page.locator("#fit-view").click()
                view = painted_view(page, manifest_url, node, start)
            click_canvas_tile(page, node, tile, view)
            assert selected_cell(page) == selected
    first_frame = page.evaluate("window.repeatHandoffs.length")
    steps = 0
    for _ in range(max_steps):
        if page.locator("#depth-label").text_content() == depth_label(stop):
            break
        zoom_step(page, manifest_url, node, start, cell, direction, control, wheel_distance)
        steps += 1
        try:
            page.wait_for_function(
                "depth => document.getElementById('depth-label').textContent === depth",
                arg=depth_label(stop), timeout=200,
            )
        except PlaywrightTimeoutError:
            current = page.locator("#depth-label").text_content()
            assert current in (depth_label(start), depth_label(stop)), f"Unexpected zoom destination: {current}"
    show_state(page, catalog, target, stop)
    selected_after = selected_cell(page)
    assert selected_after == (selected if direction == "out" else ""), f"Invalid selection at depth {stop}: {selected_after}"
    # Capture the handoff itself because continued scrolling may paint another view immediately afterward.
    before, after = handoff_frames(page, manifest_url, node, target, start, stop, first_frame)
    parent, parent_view, child, child_view = ((node, before, target, after) if direction == "in"
                                               else (target, after, node, before))
    crop = crop_rectangle(parent_view, parent, cell)
    image = (child_view["x"], child_view["y"], child_view["scale"] * child["width"],
             child_view["scale"] * child["height"])
    alignment = max(abs(a - b) for a, b in zip(crop, image))
    assert alignment < 0.02, f"Depth {start} to {stop} moved its source crop by {alignment:.4f} px"
    return {
        "direction": direction, "control": control, "zoom_steps": steps, "from_depth": start, "to_depth": stop,
        "from_species": node["species"], "to_species": target["species"], "source_cell": cell,
        "selected_after": selected_after, "max_alignment_delta_css_px": alignment,
        "wheel_delta_css_px": (-wheel_distance if direction == "in" else wheel_distance) if control == "wheel" else None,
    }


def check_repeat(url, family="venusaur", *, one_wheel_roundtrip=False, no_method_controls=False):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(CANVAS_SELECTION_PROBE)
        page.add_init_script("""(() => {
          if (window !== window.top) return;
          window.repeatPaint = Object.create(null);
          window.repeatHandoffs = [];
          let previous;
          let scene;
          let needsScene = false;
          const context = CanvasRenderingContext2D.prototype;
          const clear = context.clearRect, draw = context.drawImage, fill = context.fillRect;
          const publishScene = () => {
            if (!scene) return;
            const current = scene;
            scene = null;
            if (previous && previous.depth !== current.depth) window.repeatHandoffs.push({previous, current});
            previous = current;
            (window.repeatPaint[current.depth] ??= Object.create(null))[current.url] = current;
          };
          context.clearRect = function (...args) {
            if (this.canvas.id === 'artwork') {
              publishScene();
              needsScene = true;
            }
            return clear.apply(this, args);
          };
          context.fillRect = function (...args) {
            if (this.canvas.id === 'artwork' && this.globalCompositeOperation === 'destination-out') {
              // Inward transitions fade out the parent underlay before drawing the active scene.
              scene = null;
              needsScene = true;
            }
            return fill.apply(this, args);
          };
          context.drawImage = function (source, ...args) {
            const result = draw.call(this, source, ...args);
            if (this.canvas.id !== 'artwork' || !needsScene) return result;
            needsScene = false;
            if (source instanceof HTMLImageElement && source.complete && source.naturalWidth &&
                !source.src.startsWith('blob:')) {
              const depth = document.getElementById('depth-label').textContent;
              const transform = this.getTransform();
              scene = {depth, url: source.src, x: transform.e, y: transform.f, scale: transform.a};
              queueMicrotask(publishScene);
            }
            return result;
          };
        })();""")
        response = page.request.get(urljoin(url.rstrip("/") + "/", "data/catalog.json"))
        assert response.ok, "Gallery catalog is unavailable"
        catalog, catalog_hash = read_served_document(response.body())
        if no_method_controls:
            validate_photoquilt_only_catalog(catalog)
        entry = cycle_gallery(catalog, family)
        manifest_url, manifest = gallery_manifest(page, url, entry)
        species = evolution_order(catalog, family)
        path, cells = repeat_path(manifest, species)
        page.goto(url)
        expect(page.locator("#viewer-state")).to_be_hidden()
        use_manual_zoom(page)
        photoquilt = page.locator('[data-method="photoquilt"]')
        if no_method_controls:
            assert_no_method_controls(page)
        elif not photoquilt.is_disabled():
            expect(photoquilt).to_have_attribute("aria-pressed", "true")
        select_species(page, catalog, family)
        show_state(page, catalog, path[0], 0)
        if not no_method_controls:
            expect(photoquilt).to_have_attribute("aria-pressed", "true")
        direct, shared = check_index_bindings(page, url, catalog, family, path, manifest_url)
        base_route = "direct" if species[-1] in direct else "branch"
        if base_route == "branch":
            open_branch_base(page, catalog, path, cells)
        base, previous = len(path) - 1, len(path) - 2
        out = traverse(page, catalog, manifest_url, path, cells, base, previous, "wheel", max_steps=1)
        assert out["zoom_steps"] == 1, "A fitted base stage should open its parent on one zoom-out step"
        if one_wheel_roundtrip:
            # The reverse step also crosses the handoff threshold above fit.
            back = traverse(page, catalog, manifest_url, path, cells, previous, base, "wheel",
                            max_steps=1, wheel_distance=240)
            assert back["zoom_steps"] == 1, "The same crop should return to the base on one zoom-in step"
        else:
            back = traverse(page, catalog, manifest_url, path, cells, previous, base, "button")
        select_species(page, catalog, family)
        show_state(page, catalog, path[0], 0)
        moves = []
        top_depth = 2 * len(path)
        depths = [*range(top_depth + 1), *range(top_depth - 1, -1, -1)]
        for start, stop in zip(depths, depths[1:]):
            control = "button" if min(start, stop) == top_depth - 2 else "wheel"
            moves.append(traverse(page, catalog, manifest_url, path, cells, start, stop, control))
        methods = []
        if no_method_controls:
            select_species(page, catalog, family)
            show_state(page, catalog, path[0], 0)
            reverse_roundtrip = [
                traverse(page, catalog, manifest_url, path, cells, 0, -1, "wheel", max_steps=1),
                traverse(page, catalog, manifest_url, path, cells, -1, 0, "wheel"),
            ]
            assert_no_method_controls(page)
        else:
            for method in ("guided", "bootstrap", "photoquilt"):
                tab = page.locator(f'[data-method="{method}"]')
                if tab.is_disabled():
                    continue
                tab.click()
                expect(tab).to_have_attribute("aria-pressed", "true")
                show_state(page, catalog, path[0], 0)
                methods.append(method)
        assert not errors, errors
        browser.close()
        result = {
            "url": url, "catalog_sha256": catalog_hash, "manifest_url": manifest_url,
            "family": family, "species": species, "manifest_sha256": entry["manifest_sha256"],
            "synthetic_fixture": manifest.get("synthetic_browser_fixture", False),
            "default_method": "photoquilt", "method_tabs": methods,
            "direct_earlier_records": direct, "shared_earlier_records": shared,
            "base_route": base_route, "base_roundtrip": [out, back],
            "direct_base_roundtrip": [out, back] if base_route == "direct" else [],
            "moves": moves, "page_errors": errors,
        }
        if no_method_controls:
            result["root_reverse_roundtrip"] = reverse_roundtrip
        if family == "venusaur":
            result["direct_bulbasaur_roundtrip"] = result["direct_base_roundtrip"]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Staged or deployed Pokédex URL")
    source.add_argument("--synthetic-dist", type=Path, help="Legacy static export with current frontend code")
    parser.add_argument("--family", default="venusaur", help="Final species of the PhotoQuilt line")
    parser.add_argument("--one-wheel-roundtrip", action="store_true", help="Require one wheel step in both base roundtrip directions")
    parser.add_argument("--no-method-controls", action="store_true", help="Check the PhotoQuilt-only Pokédex and its reverse root seam")
    parser.add_argument("--output", type=Path, help="Write JSON evidence to this file")
    args = parser.parse_args()
    with (synthetic_site(args.synthetic_dist, args.family) if args.synthetic_dist else nullcontext(args.url)) as url:
        report = check_repeat(url, args.family, one_wheel_roundtrip=args.one_wheel_roundtrip,
                              no_method_controls=args.no_method_controls)
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
