"""Exercise the real exported gallery in headless Chromium.

Run the static server separately, then:
  .venv/bin/python scripts/browser_check.py --url http://127.0.0.1:3000
  .venv/bin/python scripts/browser_check.py --expected-pairs recipes/gallery-v2.json
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin


METHODS = {"bootstrap", "guided"}
COMPARISON_METHODS = {"photoquilt"}

# The newer viewer exposes selection as the white canvas outline.
CANVAS_SELECTION_PROBE = """(() => {
  if (window !== window.top) return;
  window.__mosaicSelectedCell = '';
  const context = CanvasRenderingContext2D.prototype;
  const clear = context.clearRect, stroke = context.strokeRect;
  context.clearRect = function(...args) {
    if (this.canvas.id === 'artwork') window.__mosaicSelectedCell = '';
    return clear.apply(this, args);
  };
  context.strokeRect = function(x, y, width, height) {
    if (this.canvas.id === 'artwork' && this.strokeStyle === '#ffffff') {
      const halfLine = this.lineWidth / 2;
      const row = Math.round((y - halfLine) / (height + this.lineWidth));
      const col = Math.round((x - halfLine) / (width + this.lineWidth));
      window.__mosaicSelectedCell = `${row}:${col}`;
    }
    return stroke.call(this, x, y, width, height);
  };
})();"""


def expected_pairs(profile):
    """Read only species/method lists; other release-profile fields are allowed."""
    values = {}
    for key in ("species", "methods"):
        items = profile.get(key)
        if (not isinstance(items, list) or not items
                or any(not isinstance(item, str) or not re.fullmatch(r"[a-z0-9-]+", item) for item in items)
                or len(set(items)) != len(items)):
            raise ValueError(f"Release {key} must be a nonempty list of unique names")
        values[key] = items
    if set(values["methods"]) - METHODS:
        raise ValueError("Unsupported generation method in release profile")
    return [(species, method) for species in values["species"] for method in values["methods"]]


def gallery_entries(catalog, expected=(), *, require_six=False):
    entries = catalog.get("gallery")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The browser check requires a nonempty generated gallery")
    names = {item["name"] for item in catalog["species"]}
    pairs = set()
    for entry in entries:
        species, method = entry.get("species"), entry.get("method")
        if species not in names or not isinstance(species, str) or not re.fullmatch(r"[a-z0-9-]+", species):
            raise ValueError("Gallery entry does not identify a valid catalog species")
        if method not in METHODS | COMPARISON_METHODS or not isinstance(entry.get("manifest"), str):
            raise ValueError("Gallery entry has an invalid method or manifest")
        pair = (species, method)
        if pair in pairs:
            raise ValueError(f"Duplicate gallery pair: {pair}")
        pairs.add(pair)
    missing = set(expected) - pairs
    if missing:
        raise ValueError(f"Missing expected gallery pairs: {sorted(missing)}")
    if require_six and len(entries) != 6:
        raise ValueError("Legacy --require-six expects exactly six gallery entries")
    return entries


def generated_species(catalog):
    galleries = {(entry["species"], entry["method"]) for entry in catalog.get("gallery", [])}
    generated = {species for species, _ in galleries}
    for species, bindings in catalog.get("generated_views", {}).items():
        if any((binding["root_species"], method) in galleries for method, binding in bindings.items()):
            generated.add(species)
    return generated


def validate_photoquilt_only_catalog(catalog):
    methods = {entry["method"] for entry in catalog["gallery"]}
    binding_methods = {method for bindings in catalog.get("generated_views", {}).values() for method in bindings}
    if methods != {"photoquilt"} or binding_methods - {"photoquilt"}:
        raise ValueError("A Pokédex with no method controls must contain only PhotoQuilt galleries and bindings")


def assert_no_method_controls(page):
    controls = "[data-method], .method-control, #about-toggle, #about-methods"
    assert page.locator(controls).count() == 0, "Method controls remain in the Pokédex"
    text = page.locator("body").inner_text()
    assert not re.search(r"\b(?:methods?|photoquilt|bootstrapped|gradient guided)\b", text, re.I), (
        "The Pokédex still displays generation method copy"
    )


def unavailable_species(catalog):
    generated = generated_species(catalog)
    return next((entry for entry in catalog["species"] if entry["name"] not in generated), None)


def recursive_exemplar(entries):
    return next((entry for entry in entries if entry["species"] == "charizard"), entries[0] if entries else None)


def read_served_document(raw, expected_sha256=None):
    if raw.startswith(b'\x1f\x8b'):
        raw = gzip.decompress(raw)
    payload=json.loads(raw)
    if not isinstance(payload,dict):
        raise ValueError('Expected a served JSON object')
    if expected_sha256 is not None and payload.get('release_sha256')!=expected_sha256:
        raise ValueError('Actual served document does not match the expected release')
    return payload,hashlib.sha256(raw).hexdigest()


def species_name(catalog, name):
    entry = next(item for item in catalog["species"] if item["name"] == name)
    return entry.get("display_name") or name.replace("-", " ").title()


def open_catalog(page):
    panel = page.locator("#catalog-panel")
    dialog_open = panel.evaluate("panel => panel instanceof HTMLDialogElement ? panel.open : null")
    trigger = page.locator("#open-catalog")
    if dialog_open is False or (dialog_open is None and trigger.is_visible() and panel.get_attribute("aria-modal") != "true"):
        trigger.click()
    return panel


def select_catalog_species(page, name, *, search=None):
    panel = open_catalog(page)
    if search is not None:
        panel.locator("#species-search").fill(search)
    panel.locator(f'#species-list [data-species="{name}"]').click()
    page.locator("dialog#catalog-panel:modal").wait_for(state="hidden")


def select_tile(page, value, *, enter=False):
    settings = page.locator("details#atlas-settings")
    temporarily_open = settings.count() and settings.get_attribute("open") is None
    summary = settings.locator("summary")
    if temporarily_open:
        summary.click()
    try:
        page.select_option("#tile-select", value)
        if enter:
            page.click("#enter-tile")
    finally:
        if temporarily_open and settings.get_attribute("open") is not None:
            summary.click()


def enter_child(page, value):
    if page.locator("#tile-select").count():
        select_tile(page, value, enter=True)
    else:
        page.click("#child-node")


def use_manual_zoom(page):
    control = page.locator("#auto-zoom")
    default = control.count() > 0 and control.is_checked()
    if default:
        control.uncheck()
    return default


def selected_cell(page):
    return page.evaluate("document.querySelector('#tile-select')?.value ?? window.__mosaicSelectedCell")


def select_gallery(page, catalog, entry, *, no_method_controls=False):
    select_catalog_species(page, entry["species"])
    if not no_method_controls:
        method = page.locator(f'[data-method="{entry["method"]}"]')
        method.click()
    page.locator("#viewer-state").wait_for(state="hidden")
    assert page.locator("#species-title").text_content() == species_name(catalog, entry["species"])
    if no_method_controls:
        assert_no_method_controls(page)
    else:
        assert method.get_attribute("aria-pressed") == "true"
    assert page.locator("#depth-label").inner_text() == "ROOT VIEW"


def check_pair(page, url, catalog, entry, report, *, mobile=False, no_method_controls=False):
    select_gallery(page, catalog, entry, no_method_controls=no_method_controls)
    _, manifest = gallery_manifest(page, url, entry, report=report)
    outer = manifest["nodes"][manifest["root_id"]]
    children = [tile for tile in outer.get("tiles", []) if tile.get("child_id")]
    legacy = page.locator("#tile-select").count() > 0
    if legacy:
        options = page.locator("#tile-select option").evaluate_all(
            "items => items.filter(x => x.textContent.includes('expandable')).map(x => x.value)")
        assert len(options) == len(children), f"Recursive tile selector mismatch: {entry}"
    else:
        assert f"· {len(children)} expandable" in page.locator("#node-summary").text_content(), entry
    label = f'{entry["species"]}/{entry["method"]}'
    if mobile:
        label = f"mobile {label}"
    if children:
        tile = children[0]
        enter_child(page, f'{tile["row"]}:{tile["col"]}')
        page.locator("#viewer-state").wait_for(state="hidden")
        assert page.locator("#depth-label").inner_text() == "DEPTH 1"
        page.click("#parent-node")
        page.locator("#viewer-state").wait_for(state="hidden")
        assert page.locator("#depth-label").inner_text() == "ROOT VIEW"
        report["checks"].append(f"{label}: root, child, parent")
    else:
        assert page.locator("#enter-tile" if legacy else "#child-node").is_disabled()
        report["checks"].append(f"{label}: root, no recursive child declared")
    return bool(children)


def gallery_manifest(page, base_url, entry, *, report=None):
    manifest_url = urljoin(base_url.rstrip("/") + "/data/catalog.json", entry["manifest"])
    response = page.request.get(manifest_url)
    assert response.ok, f"Manifest unavailable: {manifest_url}"
    expected_release = report.get("release_sha256") if report is not None and entry["method"] in METHODS else None
    manifest, digest = read_served_document(response.body(), expected_release)
    if "manifest_sha256" in entry:
        assert digest == entry["manifest_sha256"], "Served manifest differs from its catalog entry"
    assert (manifest["species"], manifest["method"]) == (entry["species"], entry["method"])
    if report is not None:
        key=f'{entry["species"]}/{entry["method"]}'
        evidence={'url':manifest_url,'sha256':digest,'run_hash':manifest['run_hash'],
                  'release_sha256':manifest.get('release_sha256')}
        previous=report.setdefault('served_manifests',{}).get(key)
        assert previous is None or previous==evidence, 'Served manifest changed during browser QA'
        report['served_manifests'][key]=evidence
    return manifest_url, manifest


def check_native_tile_detail(page, base_url, entry, report):
    """Require a decoded manifest tile to be painted, not just requested."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    manifest_url, manifest = gallery_manifest(page, base_url, entry,report=report)
    root = manifest["nodes"][manifest["root_id"]]
    native_urls = [urljoin(manifest_url, tile["image"])
                   for tile in root["tiles"] if tile.get("image")]
    assert native_urls, "Root has no native tile assets to inspect"
    page.evaluate("window.__mosaicPaintedImages = Object.create(null)")
    zoom_clicks = 0
    for _ in range(8):
        page.click("#zoom-in")
        zoom_clicks += 1
        try:
            page.wait_for_function(
                "urls => urls.some(url => window.__mosaicPaintedImages[url]?.draws > 0)",
                arg=native_urls, timeout=500)
            break
        except PlaywrightTimeoutError:
            pass
    page.wait_for_function(
        "urls => urls.some(url => window.__mosaicPaintedImages[url]?.draws > 0)",
        arg=native_urls, timeout=10_000)
    painted = page.evaluate(
        "urls => Object.fromEntries(urls.filter(url => window.__mosaicPaintedImages[url])"
        ".map(url => [url, window.__mosaicPaintedImages[url]]))", native_urls)
    assert painted and all(item["width"] > 0 and item["height"] > 0 and item["draws"] > 0
                           for item in painted.values()), painted
    report["native_tile_detail"] = {"species": entry["species"], "method": entry["method"],
                                    "zoom_clicks": zoom_clicks, "painted_tiles": painted}
    report["checks"].append("zoom paints decoded native tile assets, beyond the preview")
    page.click("#fit-view")


def check_keyboard_recursion(page, base_url, entry, report):
    manifest_url, manifest = gallery_manifest(page, base_url, entry, report=report)
    root = manifest["nodes"][manifest["root_id"]]
    tile = next(tile for tile in root["tiles"] if tile.get("child_id"))
    pick_tile(page, root, tile, urljoin(manifest_url, root["preview"]))
    page.locator("#artwork").focus()
    page.keyboard.press("Enter")
    page.wait_for_function("document.getElementById('depth-label').textContent === 'DEPTH 1'")
    page.locator("#viewer-state").wait_for(state="hidden")
    page.locator("#artwork").focus()
    page.keyboard.press("Backspace")
    page.wait_for_function("document.getElementById('depth-label').textContent === 'ROOT VIEW'")
    page.locator("#viewer-state").wait_for(state="hidden")
    report["checks"].append("canvas keyboard Enter enters a child and Backspace returns to its parent")


def painted_canvas_view(page, preview_url):
    """Read the actual transform recorded when the node preview was painted."""
    result = page.evaluate("""url => {
      const painted = window.__mosaicPaintedImages[url];
      const box = document.getElementById('artwork').getBoundingClientRect();
      return painted?.view ? { ...painted.view, width: box.width, height: box.height,
                              left: box.left, top: box.top, draws: painted.draws } : null;
    }""", preview_url)
    assert result and result["scale"] > 0 and result["draws"] > 0, "No actual painted node transform"
    return result


def canvas_tile_center(view, node, tile):
    x = view["x"] + (tile["col"] + 0.5) * node["width"] / node["grid"] * view["scale"]
    y = view["y"] + (tile["row"] + 0.5) * node["height"] / node["grid"] * view["scale"]
    return x, y


def click_canvas_tile(page, node, tile, view, *, double_click=False):
    box = page.locator("#artwork").bounding_box()
    x, y = canvas_tile_center(view, node, tile)
    assert 0 < x < box["width"] and 0 < y < box["height"], "Chosen tile is outside the viewport"
    click = page.mouse.dblclick if double_click else page.mouse.click
    click(box["x"] + x, box["y"] + y)
    return {"row": tile["row"], "col": tile["col"], "canvas_point": {"x": x, "y": y}}


def pick_tile(page, node, tile, preview_url):
    if page.locator("#tile-select").count():
        select_tile(page, f'{tile["row"]}:{tile["col"]}')
    else:
        click_canvas_tile(page, node, tile, painted_canvas_view(page, preview_url))
        assert selected_cell(page) == f'{tile["row"]}:{tile["col"]}'


def double_click_tile(page, node, tile, preview_url):
    page.locator("#artwork").scroll_into_view_if_needed()
    return click_canvas_tile(page, node, tile, painted_canvas_view(page, preview_url), double_click=True)


def assert_fitted_image(view, width, height, *, row=0, col=0):
    """Require the selected image rectangle centered and filling one inset axis."""
    padding = 16 if view["width"] < 600 else 40
    drawn_width, drawn_height = width * view["scale"], height * view["scale"]
    center_x = view["x"] + (col + 0.5) * drawn_width
    center_y = view["y"] + (row + 0.5) * drawn_height
    assert abs(center_x - view["width"] / 2) < 1, "Double-click image was not horizontally centered"
    assert abs(center_y - view["height"] / 2) < 1, "Double-click image was not vertically centered"
    available_width, available_height = view["width"] - 2 * padding, view["height"] - 2 * padding
    assert drawn_width <= available_width + 1 and drawn_height <= available_height + 1, "Fitted image extends beyond the inset viewport"
    assert max(drawn_width / available_width, drawn_height / available_height) > 0.999, "Double-click did not fill the available image viewport"


def canvas_interaction_snapshot(page):
    snapshot = page.evaluate("""() => {
      const canvas = document.getElementById('artwork'), matrix = canvas.getContext('2d').getTransform();
      return { depth: document.getElementById('depth-label').textContent,
               loading: !document.getElementById('viewer-state').hidden,
               transform: [matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f],
               backing_width: canvas.width, backing_height: canvas.height,
               canvas_data_url: canvas.toDataURL('image/png') };
    }""")
    snapshot["selection"] = selected_cell(page)
    raw = snapshot.pop("canvas_data_url")
    snapshot["canvas_data_url_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    return snapshot


def check_double_click_suppression(page, base_url, catalog, entry, report):
    """Exercise trusted two-press drag events and a real held preview response."""
    manifest_url, manifest = gallery_manifest(page, base_url, entry, report=report)
    root = manifest["nodes"][manifest["root_id"]]
    parent_tile = next(tile for tile in root["tiles"] if tile.get("child_id"))
    other = next(tile for tile in root["tiles"] if not tile.get("child_id"))
    preview_url = urljoin(manifest_url, root["preview"])
    page.click("#fit-view")
    pick_tile(page, root, other, preview_url)
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    before_view = painted_canvas_view(page, preview_url)
    before_state = canvas_interaction_snapshot(page)
    trace_start = page.evaluate("window.__mosaicPointerEvents.length")
    x = before_view["left"] + before_view["x"] + (parent_tile["col"] + 0.5) * root["width"] / root["grid"] * before_view["scale"]
    y = before_view["top"] + before_view["y"] + (parent_tile["row"] + 0.5) * root["height"] / root["grid"] * before_view["scale"]
    page.mouse.move(x, y)
    page.mouse.down(click_count=1)
    page.mouse.move(x + 30, y)
    page.mouse.move(x, y)
    page.mouse.up(click_count=1)
    page.mouse.down(click_count=2)
    page.mouse.up(click_count=2)
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    after_view = painted_canvas_view(page, preview_url)
    after_state = canvas_interaction_snapshot(page)
    events = page.evaluate("start => window.__mosaicPointerEvents.slice(start)", trace_start)
    assert any(event["type"] == "dblclick" and event["detail"] == 2 and event["trusted"] for event in events), "Drag suppression check did not generate a trusted native double-click"
    assert after_state["selection"] == before_state["selection"], "Rejected drag sequence changed selection"
    assert after_state["depth"] == before_state["depth"] == "ROOT VIEW", "Rejected drag sequence entered a node"
    assert not after_state["loading"]
    assert all(abs(after_view[key] - before_view[key]) < 1e-8 for key in ("scale", "x", "y")), "Rejected drag sequence changed the displayed transform"
    drag_evidence = {"before": before_state, "after": after_state, "before_view": before_view,
                     "after_view": after_view, "events": events, "first_press_drag_pixels": 30}

    response = page.request.get(preview_url)
    assert response.ok, "Loading-check preview is unavailable"
    payload, mime, held = response.body(), response.headers.get("content-type", "image/webp"), []
    def hold(route):
        held.append(route)
    page.route(preview_url, hold)
    try:
        select_catalog_species(page, entry["species"])
        for _ in range(40):
            if held:
                break
            page.wait_for_timeout(50)
        assert held, "The loading check did not intercept the real preview"
        page.locator("#viewer-state").wait_for(state="visible")
        page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
        loading_before = canvas_interaction_snapshot(page)
        assert loading_before["loading"] and loading_before["selection"] == ""
        page.mouse.dblclick(x, y)
        loading_after = canvas_interaction_snapshot(page)
        assert loading_after == loading_before, "Double-click changed node, selection, canvas or transform while the actual preview was loading"
    finally:
        for route in held:
            route.fulfill(status=200, content_type=mime, body=payload)
        page.unroute(preview_url, hold)
    page.locator("#viewer-state").wait_for(state="hidden")
    assert page.locator("#depth-label").inner_text() == "ROOT VIEW"
    report["double_click_suppression"] = {
        "species": entry["species"], "method": entry["method"], "drag_sequence": drag_evidence,
        "loading_preview_url": preview_url, "loading_before": loading_before,
        "loading_after": loading_after, "held_real_preview_responses": len(held),
    }
    report["checks"].append("trusted first-press drag plus clean second press cannot navigate/select/refit; double-click during a held real preview leaves the canvas and selection unchanged")


def check_double_click_navigation(page, base_url, entry, report):
    """Use actual mouse double-clicks for child entry, leaf fit and whole fit."""
    manifest_url, manifest = gallery_manifest(page, base_url, entry, report=report)
    root = manifest["nodes"][manifest["root_id"]]
    parent_tile = next(tile for tile in root["tiles"] if tile.get("child_id"))
    child = manifest["nodes"][parent_tile["child_id"]]
    root_preview = urljoin(manifest_url, root["preview"])
    child_preview = urljoin(manifest_url, child["preview"])
    page.click("#fit-view")
    # Leave a different selection behind: pointer hit testing must choose the
    # double-clicked tile, rather than entering whichever tile was selected.
    other = next(tile for tile in root["tiles"] if not tile.get("child_id"))
    pick_tile(page, root, other, root_preview)
    draws_before = page.evaluate("url => window.__mosaicPaintedImages[url]?.draws || 0", child_preview)
    entered_at = double_click_tile(page, root, parent_tile, root_preview)
    page.wait_for_function("document.getElementById('depth-label').textContent === 'DEPTH 1'")
    page.locator("#viewer-state").wait_for(state="hidden")
    page.wait_for_function("args => (window.__mosaicPaintedImages[args.url]?.draws || 0) > args.before",
                           arg={"url": child_preview, "before": draws_before})
    child_fit = painted_canvas_view(page, child_preview)
    assert_fitted_image(child_fit, child["width"], child["height"])

    leaves = [tile for tile in child["tiles"] if not tile.get("child_id")]
    leaf = min(leaves, key=lambda tile: (tile["row"] + 0.5 - child["grid"] / 2) ** 2
                                     + (tile["col"] + 0.5 - child["grid"] / 2) ** 2)
    page.click("#zoom-in")
    page.click("#zoom-in")
    leaf_at = double_click_tile(page, child, leaf, child_preview)
    leaf_fit = painted_canvas_view(page, child_preview)
    assert_fitted_image(leaf_fit, child["width"] / child["grid"], child["height"] / child["grid"],
                        row=leaf["row"], col=leaf["col"])
    assert selected_cell(page) == f'{leaf["row"]}:{leaf["col"]}'
    assert page.locator("#depth-label").inner_text() == "DEPTH 1"

    page.click("#fit-view")
    page.locator("#artwork").hover()
    page.mouse.wheel(0, 40)
    outside_view = painted_canvas_view(page, child_preview)
    assert outside_view["x"] > 5 and outside_view["y"] > 5, "Background check requires actual empty canvas"
    page.mouse.dblclick(outside_view["left"] + 5, outside_view["top"] + 5)
    background_fit = painted_canvas_view(page, child_preview)
    assert_fitted_image(background_fit, child["width"], child["height"])
    assert selected_cell(page) == ""
    assert page.locator("#depth-label").inner_text() == "DEPTH 1"

    page.click("#parent-node")
    page.locator("#viewer-state").wait_for(state="hidden")
    assert page.locator("#depth-label").inner_text() == "ROOT VIEW"
    root_leaves = [tile for tile in root["tiles"] if not tile.get("child_id")]
    root_leaf = min(root_leaves, key=lambda tile: (tile["row"] + 0.5 - root["grid"] / 2) ** 2
                                               + (tile["col"] + 0.5 - root["grid"] / 2) ** 2)
    root_leaf_at = double_click_tile(page, root, root_leaf, root_preview)
    root_leaf_fit = painted_canvas_view(page, root_preview)
    assert_fitted_image(root_leaf_fit, root["width"] / root["grid"], root["height"] / root["grid"],
                        row=root_leaf["row"], col=root_leaf["col"])
    assert page.locator("#depth-label").inner_text() == "ROOT VIEW"
    page.click("#fit-view")
    report["double_click_navigation"] = {
        "species": entry["species"], "method": entry["method"],
        "root_node": root["id"], "child_node": child["id"],
        "entered_at": entered_at, "child_auto_fit": child_fit,
        "child_leaf_at": leaf_at, "child_leaf_fit": leaf_fit,
        "background_whole_fit": background_fit, "parent_returned": True,
        "root_leaf_at": root_leaf_at, "root_leaf_fit": root_leaf_fit,
    }
    report["checks"].append("actual double-click enters and auto-fits a child, fits clicked leaf pictures, and fits the whole mosaic on empty canvas")


def check_stale_image(page, base_url, catalog, slow_entry, other_entry, report, *, no_method_controls=False):
    """Hold a real preview, change selection, then release the old response."""
    select_gallery(page, catalog, slow_entry, no_method_controls=no_method_controls)
    manifest_url, manifest = gallery_manifest(page, base_url, slow_entry,report=report)
    preview_url = urljoin(manifest_url, manifest["nodes"][manifest["root_id"]]["preview"])
    response = page.request.get(preview_url)
    assert response.ok, "Race-check preview is unavailable"
    payload = response.body()
    mime = response.headers.get("content-type", "image/webp")
    delayed = []

    def hold(route):
        delayed.append(route)

    page.route(preview_url, hold)
    try:
        page.evaluate("url => { window.__mosaicLoadedImages[url] = false; }", preview_url)
        # This species click reloads the active root while retaining its method.
        select_catalog_species(page, slow_entry["species"])
        for _ in range(40):
            if delayed:
                break
            page.wait_for_timeout(50)
        assert delayed, "The browser did not request the delayed real preview"
        page.evaluate("window.__mosaicPaintedImages = Object.create(null)")
        select_gallery(page, catalog, other_entry, no_method_controls=no_method_controls)
        for route in delayed:
            route.fulfill(status=200, content_type=mime, body=payload)
        page.wait_for_function("url => window.__mosaicLoadedImages[url] === true", arg=preview_url, timeout=10_000)
        assert not page.evaluate("url => !!window.__mosaicPaintedImages[url]", preview_url), "A stale preview replaced the new selection"
        assert page.locator("#species-title").text_content() == species_name(catalog, other_entry["species"])
        if not no_method_controls:
            assert page.locator(f'[data-method="{other_entry["method"]}"]').get_attribute("aria-pressed") == "true"
        assert page.locator("#viewer-state").is_hidden()
        report["checks"].append("delayed real preview cannot paint over a newer gallery selection")
    finally:
        page.unroute(preview_url, hold)


def check_kanto_index(page, catalog, report, *, require_complete=False):
    kanto = [entry for entry in catalog["species"] if 1 <= entry["id"] <= 151]
    if require_complete:
        assert {entry["id"] for entry in kanto} == set(range(1, 152)), "The catalog must contain all 151 Kanto records"
    names = {entry["name"] for entry in kanto}
    available = generated_species({
        **catalog,
        "gallery": [entry for entry in catalog["gallery"] if entry["species"] in names],
    }) & names
    panel = open_catalog(page)
    filter_toggle = panel.locator("#available-only")
    default_filter = filter_toggle.is_checked()
    filter_toggle.uncheck()
    status = panel.locator("#species-list [data-species]").evaluate_all(
        "rows => Object.fromEntries(rows.map(row => [row.dataset.species, !row.disabled]))")
    assert status.keys() == names, f"Pokédex index scope differs from Gen I: {sorted(status.keys() ^ names)}"
    assert {name for name, enabled in status.items() if enabled} == available, "Generated availability does not match the catalog"
    inactive = next((entry for entry in kanto if entry["name"] not in available), None)
    if inactive:
        page.fill("#species-search", inactive["name"])
        row = panel.locator(f'#species-list [data-species="{inactive["name"]}"]')
        assert row.is_visible() and row.is_disabled()
        assert row.locator(".species-availability").text_content() == "Not generated"
        selected = page.locator("#species-title").inner_text()
        row.scroll_into_view_if_needed()
        box = row.bounding_box()
        center = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert row.evaluate("(element, point) => element.contains(document.elementFromPoint(...point))", center)
        page.mouse.click(*center)
        assert page.locator("#species-title").inner_text() == selected
        assert panel.evaluate("panel => panel instanceof HTMLDialogElement ? panel.matches(':modal') : panel.getAttribute('aria-modal') === 'true'")
        filter_toggle.check()
        assert not row.count(), "Generated-only search still shows inactive records"
        page.fill("#species-search", "")
    filter_toggle.set_checked(default_filter)
    page.click("#close-catalog")
    report["kanto_index"] = {
        "indexed": len(names), "active": len(available), "inactive": len(names - available),
    }
    report["checks"].append("mobile Kanto index, searchable inactive records, and generated-only filter")


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--output", type=Path, default=Path("runs/browser"))
    parser.add_argument("--require-six", action="store_true", help="Legacy check for exactly six gallery entries")
    parser.add_argument("--expected-pairs", type=Path, help="Release JSON containing species and methods lists")
    parser.add_argument("--all-mobile-pairs", action="store_true", help="Check each gallery pair in the mobile catalog too")
    parser.add_argument("--require-kanto-index", action="store_true", help="Require all 151 Gen I entries in the index")
    parser.add_argument("--no-method-controls", action="store_true", help="Require a PhotoQuilt-only catalog and no method controls")
    args = parser.parse_args()
    profile = json.loads(args.expected_pairs.read_text()) if args.expected_pairs else None
    required = expected_pairs(profile) if profile is not None else []
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"checks": [], "page_errors": [], "skipped_checks": [],
              "expected_pairs": [list(pair) for pair in required]}
    if profile is not None:
        report['release_sha256'] = hashlib.sha256(json.dumps(profile, sort_keys=True,
            ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.set_default_timeout(15_000)
        page.add_init_script(CANVAS_SELECTION_PROBE)
        # Successful drawImage calls prove actual decoding and canvas painting.
        page.add_init_script("""(() => {
          if (window !== window.top) return;
          window.__mosaicPaintedImages = Object.create(null);
          window.__mosaicLoadedImages = Object.create(null);
          window.__mosaicPointerEvents = [];
          document.addEventListener('DOMContentLoaded', () => {
            const canvas = document.getElementById('artwork');
            for (const type of ['pointerdown', 'pointermove', 'pointerup', 'click', 'dblclick']) {
              canvas.addEventListener(type, event => {
                window.__mosaicPointerEvents.push({ type: event.type, detail: event.detail,
                  x: event.clientX, y: event.clientY, buttons: event.buttons, trusted: event.isTrusted });
              }, true);
            }
          });
          const NativeImage = window.Image;
          window.Image = function(...args) {
            const image = new NativeImage(...args);
            image.addEventListener('load', () => {
              window.__mosaicLoadedImages[image.currentSrc || image.src] = true;
            });
            return image;
          };
          window.Image.prototype = NativeImage.prototype;
          const original = CanvasRenderingContext2D.prototype.drawImage;
          CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
            const result = original.call(this, source, ...args);
            if (source instanceof HTMLImageElement && source.complete && source.naturalWidth > 0) {
              const url = source.dataset.mosaicSource || source.currentSrc || source.src;
              const old = window.__mosaicPaintedImages[url];
              window.__mosaicPaintedImages[url] = {
                width: source.naturalWidth, height: source.naturalHeight,
                draws: (old?.draws || 0) + 1,
                view: { scale: this.getTransform().a / Math.min(window.devicePixelRatio || 1, 2),
                        x: this.getTransform().e / Math.min(window.devicePixelRatio || 1, 2),
                        y: this.getTransform().f / Math.min(window.devicePixelRatio || 1, 2) }
              };
            }
            return result;
          };
        })();""")
        page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        catalog_response = page.request.get(args.url.rstrip("/") + "/data/catalog.json")
        assert catalog_response.ok, "Gallery catalog is unavailable"
        catalog,catalog_digest = read_served_document(catalog_response.body(),report.get('release_sha256'))
        report['served_catalog']={'url':args.url.rstrip('/')+'/data/catalog.json','sha256':catalog_digest,
                                  'release_sha256':catalog.get('release_sha256')}
        entries = gallery_entries(catalog, required, require_six=args.require_six)
        if args.no_method_controls:
            validate_photoquilt_only_catalog(catalog)
        report["tested_pairs"] = [{"species": entry["species"], "method": entry["method"]} for entry in entries]
        page.goto(args.url, wait_until="networkidle")
        page.locator("#viewer-state").wait_for(state="hidden")
        if args.no_method_controls:
            assert_no_method_controls(page)
            report["method_controls_present"] = False
        initial = page.locator('#species-list [data-species][aria-current="true"]').get_attribute("data-species")
        assert initial in {entry["species"] for entry in entries}
        report["checks"].append(f"initial generated {initial} opens")
        recursive = []
        for entry in entries:
            if check_pair(page, args.url, catalog, entry, report, no_method_controls=args.no_method_controls):
                recursive.append(entry)
        exemplar = recursive_exemplar(recursive)
        if exemplar:
            default_auto = use_manual_zoom(page)
            select_gallery(page, catalog, exemplar, no_method_controls=args.no_method_controls)
            before = page.locator("#zoom-level").inner_text()
            page.click("#zoom-in")
            assert page.locator("#zoom-level").inner_text() != before
            page.click("#fit-view")
            check_native_tile_detail(page, args.url, exemplar, report)
            check_keyboard_recursion(page, args.url, exemplar, report)
            check_double_click_suppression(page, args.url, catalog, exemplar, report)
            check_double_click_navigation(page, args.url, exemplar, report)
            if default_auto:
                page.check("#auto-zoom")
            report["checks"].append("zoom and fit")
        else:
            exemplar = entries[0]
            select_gallery(page, catalog, exemplar, no_method_controls=args.no_method_controls)
            report["skipped_checks"].append("recursive keyboard/native exemplar: no recursive root in catalog")
        alternate = next((entry for entry in entries if entry["species"] != exemplar["species"]),
                         next((entry for entry in entries if entry != exemplar), None))
        if alternate:
            check_stale_image(page, args.url, catalog, exemplar, alternate, report,
                              no_method_controls=args.no_method_controls)
            select_gallery(page, catalog, exemplar, no_method_controls=args.no_method_controls)
        else:
            report["skipped_checks"].append("stale image race: only one gallery entry")
        page.screenshot(path=str(args.output / "desktop.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(150)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if args.no_method_controls:
            assert_no_method_controls(page)
        if args.all_mobile_pairs:
            report["tested_mobile_pairs"] = []
            for entry in entries:
                check_pair(page, args.url, catalog, entry, report, mobile=True,
                           no_method_controls=args.no_method_controls)
                report["tested_mobile_pairs"].append({"species": entry["species"], "method": entry["method"]})
        page.screenshot(path=str(args.output / "mobile.png"), full_page=True)
        check_kanto_index(page, catalog, report, require_complete=args.require_kanto_index)
        assert not report["page_errors"], report["page_errors"]
        browser.close()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
