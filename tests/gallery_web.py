"""Exercise the photo strip on a local Jekyll deployment of the camera."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = json.loads((ROOT / "examples/gallery/photos.json").read_bytes())


def check(browser, url, locale, width):
    ctx = browser.new_context(
        locale=locale,
        viewport={"width": width, "height": 800},
        has_touch=True,
        color_scheme="dark" if width == 320 else "light",
    )
    page = ctx.new_page()
    page.set_default_timeout(16000)
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(url)
    strip = page.locator("#sampleStrip")
    items = strip.locator("button")
    assert items.count() == len(PHOTOS)

    def ready(i):
        photo = PHOTOS[i]
        key = photo["id"]
        page.wait_for_function(
            "key=>state.example?.id===key && state.ready && !state.busy && !maskEditor.pending",
            arg=key,
        )
        assert not page.locator("#error").is_visible()
        assert items.nth(i).get_attribute("aria-pressed") == "true"
        assert (
            items.nth(i).inner_text()
            == photo[
                "zh" if page.locator("html").get_attribute("lang") == "zh-CN" else "en"
            ]
        )
        assert page.locator("#photoAuthor").text_content() == photo["author"]
        assert page.locator("#sampleStrip [aria-pressed=true]").count() == 1
        assert parse_qs(urlsplit(page.url).query).get("sample") == (
            [key] if i else None
        )
        assert page.evaluate("""()=>{
            const a=document.querySelector('#sampleStrip [aria-pressed=true]').getBoundingClientRect();
            const b=document.querySelector('#sampleStrip').getBoundingClientRect();
            return document.documentElement.scrollWidth <= innerWidth+1 && a.left>=b.left-1 && a.right<=b.right+1 &&
               Math.min(state.width,state.height)>=320 && state.rasters.every(r=>Math.min(...r)>=320);
        }""")

    ready(0)
    assert {urlsplit(x).path.rsplit("/", 1)[-1] for x in requests if ".webp" in x} == {
        "thumbs.webp",
        "cyclist.webp",
    }
    assert page.evaluate("state.mode===3 && state.cut===0.4")
    if width == 320:
        for i in range(1, len(PHOTOS)):
            page.locator("#samples .sample-arrow").last.tap()
            ready(i)
        page.locator("#samples .sample-arrow").last.click()
        ready(0)
        page.locator("#samples .sample-arrow").first.click()
        ready(-1)
    page.locator("#maskTask").click()
    items.nth(1).click()
    ready(1)
    assert page.locator("#maskTask").get_attribute("aria-pressed") == "true"
    assert "cat" in page.evaluate("state.active.map(x=>english[x.label])")
    assert page.evaluate("maskEditor.json().instances.every(x=>!x.manual)")
    page.locator("#language").click()
    ready(1)
    items.nth(1).press("ArrowRight")
    ready(2)
    items.nth(2).press("Home")
    ready(0)
    # A pending image must never overwrite a later selection or a local upload.
    page.evaluate(
        "()=>{for(const id of ['dog','bird','car'])document.querySelector('[data-sample='+id+']').click()}"
    )
    ready(2)
    page.locator("#file").set_input_files(ROOT / "examples/cat.png")
    page.wait_for_function(
        "()=>!state.example && state.ready && !state.busy && !maskEditor.pending"
    )
    assert not page.locator("#photoCredit").is_visible()
    assert strip.locator("[aria-pressed=true]").count() == 0
    assert "cat.png" not in page.url and "sample=" not in page.url
    page.locator("#reset").click()
    ready(0)
    page.goto(url + "?sample=tabby&model=duo&task=segment")
    ready(1)
    assert page.locator("#variant").input_value() == "duo"
    assert page.locator("#maskTask").get_attribute("aria-pressed") == "true"
    page.goto(url + "?sample=unknown")
    ready(0)
    assert not errors, errors
    assert all(
        urlsplit(x).scheme in ("blob", "data") or x.startswith(url) for x in requests
    )
    ctx.close()
    print("PASS", locale, width, "gallery", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default="http://127.0.0.1:8080/swiftbox/")
    parser.add_argument(
        "--engine", choices=["chromium", "webkit", "firefox"], default="chromium"
    )
    args = parser.parse_args()
    assert urlsplit(args.origin).hostname in (
        "localhost",
        "127.0.0.1",
        "::1",
    ) and args.origin.endswith("/swiftbox/")
    with sync_playwright() as p:
        opts = {}
        if args.engine == "chromium":
            opts["executable_path"] = shutil.which("google-chrome") or shutil.which(
                "chromium"
            )
        browser = getattr(p, args.engine).launch(headless=True, **opts)
        for loc, w in [("zh-CN", 320), ("en-US", 1250)]:
            check(browser, args.origin, loc, w)
        browser.close()
