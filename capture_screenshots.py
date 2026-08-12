"""
Captures the six dashboard screenshots make_pdf.py embeds in the report.

    python capture_screenshots.py

Uses the system Edge install via Playwright (channel="msedge") so no separate
browser binary needs to be downloaded. Run with the Flask app already serving
on http://127.0.0.1:5000 with a trained model.
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:5000"
OUT = Path(__file__).resolve().parent / "artifacts" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

VIEWPORT = {"width": 1440, "height": 900}


def shot(page, name):
    path = OUT / name
    page.screenshot(path=str(path))
    print(f"  wrote {name}  ({path.stat().st_size / 1024:.0f} KB)")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2)
        page.goto(BASE, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(1200)

        # --- 01: overview / masthead ----------------------------------------
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(1600)   # let the count-up animation finish
        shot(page, "01_overview.png")

        # --- run a real analysis so the analyzer + pipeline have live data --
        page.click("#sampleChips button[data-sample='FAKE']")
        page.wait_for_timeout(300)
        page.click("#analyzeBtn")
        page.wait_for_function(
            "document.querySelector('#verdictBody').hidden === false", timeout=30000
        )
        page.wait_for_timeout(1500)

        # --- 02: analyzer with the verdict stamp + evidence file ------------
        page.evaluate("document.querySelector('#analyzer').scrollIntoView({block:'start'})")
        page.wait_for_timeout(1000)
        shot(page, "02_analyzer.png")

        # --- 03: pipeline stepper on step 4 (stemming/lemmatization) --------
        page.evaluate("document.querySelector('#pipeline').scrollIntoView({block:'start'})")
        page.wait_for_timeout(1000)
        nodes = page.query_selector_all(".snode")
        if len(nodes) >= 4:
            nodes[3].click()
        page.wait_for_timeout(500)
        shot(page, "03_pipeline.png")

        # --- 04: model lab ----------------------------------------------------
        page.evaluate("document.querySelector('#models').scrollIntoView({block:'start'})")
        page.wait_for_timeout(1800)   # bar/ROC animations
        shot(page, "04_models.png")

        # --- 05: research gaps --------------------------------------------
        page.evaluate("document.querySelector('#gaps').scrollIntoView({block:'start'})")
        page.wait_for_timeout(1200)
        shot(page, "05_gaps.png")

        # --- 06: dataset explorer -----------------------------------------
        page.evaluate("document.querySelector('#dataset').scrollIntoView({block:'start'})")
        page.wait_for_timeout(1800)
        shot(page, "06_dataset.png")

        browser.close()

    print("\nAll screenshots captured.")


if __name__ == "__main__":
    main()
