"""Exercise the real exported gallery in headless Chromium.

Run the static server separately, then:
  .venv/bin/python scripts/browser_check.py --url http://127.0.0.1:3000
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright


def check_native_tile_detail(page, base_url, catalog, report):
    """Require a decoded manifest tile to be painted, not just requested."""
    method = page.locator('[data-method][aria-pressed="true"]').get_attribute("data-method")
    gallery = next(entry for entry in catalog["gallery"]
                   if entry["species"] == "charizard" and entry["method"] == method)
    manifest_url = urljoin(base_url.rstrip("/") + "/data/catalog.json", gallery["manifest"])
    response = page.request.get(manifest_url)
    assert response.ok, f"Manifest unavailable: {manifest_url}"
    manifest = response.json()
    root = manifest["nodes"][manifest["root_id"]]
    native_urls = [urljoin(manifest_url, tile["image"])
                   for tile in root["tiles"] if tile.get("image")]
    assert native_urls, "Root has no native tile assets to inspect"
    page.evaluate("window.__mosaicPaintedImages = Object.create(null)")
    # The renderer fetches visible native tiles only when they improve on the
    # preview. Limit both the zoom steps and each decode/paint wait.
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
    report["native_tile_detail"] = {"method": method, "zoom_clicks": zoom_clicks,
                                    "painted_tiles": painted}
    report["checks"].append("zoom paints decoded native tile assets, beyond the preview")
    page.click("#fit-view")


def check_keyboard_recursion(page, report):
    options = page.locator("#tile-select option").evaluate_all(
        "items => items.filter(x => x.textContent.includes('expandable')).map(x => x.value)")
    assert options, "No recursive tile for keyboard navigation"
    page.select_option("#tile-select", options[0])
    page.locator("#artwork").focus()
    page.keyboard.press("Enter")
    page.wait_for_function("document.getElementById('depth-label').textContent === 'DEPTH 1'")
    page.locator("#viewer-state").wait_for(state="hidden")
    page.locator("#artwork").focus()
    page.keyboard.press("Backspace")
    page.wait_for_function("document.getElementById('depth-label').textContent === 'ROOT VIEW'")
    page.locator("#viewer-state").wait_for(state="hidden")
    report["checks"].append("canvas keyboard Enter enters a child and Backspace returns to its parent")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--output", type=Path, default=Path("runs/browser"))
    parser.add_argument("--require-six", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"checks": [], "page_errors": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.set_default_timeout(15_000)
        # Record successful canvas paints of decoded image elements. A network
        # response or a cached preview alone cannot satisfy the native check.
        page.add_init_script("""(() => {
          window.__mosaicPaintedImages = Object.create(null);
          const original = CanvasRenderingContext2D.prototype.drawImage;
          CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
            const result = original.call(this, source, ...args);
            if (source instanceof HTMLImageElement && source.complete && source.naturalWidth > 0) {
              const url = source.currentSrc || source.src;
              const old = window.__mosaicPaintedImages[url];
              window.__mosaicPaintedImages[url] = {
                width: source.naturalWidth, height: source.naturalHeight,
                draws: (old?.draws || 0) + 1
              };
            }
            return result;
          };
        })();""")
        page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        page.goto(args.url, wait_until="networkidle")
        page.locator("#viewer-state").wait_for(state="hidden")
        assert page.locator("#species-title").inner_text() == "Charizard"
        report["checks"].append("initial generated Charizard opens")
        catalog = page.request.get(args.url.rstrip("/") + "/data/catalog.json").json()
        if args.require_six:
            assert len(catalog["gallery"]) == 6
        for species in ["charizard", "venusaur", "blastoise"]:
            if not any(g["species"] == species for g in catalog["gallery"]):
                continue
            page.click(f'[data-species="{species}"]')
            for method in ["bootstrap", "guided"]:
                page.click(f'[data-method="{method}"]')
                available = any(g["species"] == species and g["method"] == method for g in catalog["gallery"])
                if not available:
                    page.locator("#viewer-state").wait_for(state="visible")
                    continue
                page.locator("#viewer-state").wait_for(state="hidden")
                options = page.locator("#tile-select option").evaluate_all("items => items.filter(x => x.textContent.includes('expandable')).map(x => x.value)")
                assert options, f"No recursive entry for {species}/{method}"
                page.select_option("#tile-select", options[0])
                page.click("#enter-tile")
                page.locator("#viewer-state").wait_for(state="hidden")
                assert page.locator("#depth-label").inner_text() == "DEPTH 1"
                assert "expandable" in page.locator("#node-summary").inner_text()
                page.click("#parent-node")
                page.locator("#viewer-state").wait_for(state="hidden")
                assert page.locator("#depth-label").inner_text() == "ROOT VIEW"
                report["checks"].append(f"{species}/{method}: root, child, parent")
        page.click('[data-species="charizard"]')
        page.click('[data-method="guided"]' if any(g["method"] == "guided" and g["species"] == "charizard" for g in catalog["gallery"]) else '[data-method="bootstrap"]')
        page.locator("#viewer-state").wait_for(state="hidden")
        before = page.locator("#zoom-level").inner_text()
        page.click("#zoom-in")
        assert page.locator("#zoom-level").inner_text() != before
        page.click("#fit-view")
        check_native_tile_detail(page, args.url, catalog, report)
        check_keyboard_recursion(page, report)
        page.screenshot(path=str(args.output / "desktop.png"), full_page=True)
        report["checks"].append("zoom and fit")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(150)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(args.output / "mobile.png"), full_page=True)
        page.click("#open-catalog")
        page.fill("#species-search", "ditto")
        page.click('[data-species="ditto"]')
        assert page.locator("#viewer-state").is_visible()
        assert page.locator("#species-title").inner_text() == "Ditto"
        report["checks"].append("mobile catalog, no overflow, unavailable species")
        assert not report["page_errors"], report["page_errors"]
        browser.close()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
