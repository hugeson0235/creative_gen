"""Exercise the real exported gallery in headless Chromium.

Run the static server separately, then:
  .venv/bin/python scripts/browser_check.py --url http://127.0.0.1:3000
"""
import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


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
