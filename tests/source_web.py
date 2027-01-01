"""Compare the source a visitor can read and save with the files in this checkout."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/benchmarks"
MODELS = json.loads((REPORT / "results.json").read_bytes())["models"]
REPO = "https://github.com/NJU-SOARLAB/HeurSwiftBox/blob/main/"


def primary(key):
    if key == "swiftmask":
        return "mask/release/swiftmask.c"
    model = MODELS["max" if key == "swiftbox" else key]
    if model["family"] == "nn":
        return "benchmarks/reference.py"
    wasm = next(f["name"] for f in model["files"] if f["name"].endswith(".wasm"))
    if len(model["files"]) == 2:
        return "portable/" + wasm.replace(".wasm", ".cpp")
    folder = "mask" if key == "duo" else "mini"
    return folder + "/release/" + wasm.replace(".wasm", ".c")


def check_file(page, folder, path, download):
    page.locator("#readerCopy:enabled").wait_for()
    assert page.locator("#readerPath").text_content() == path, path
    assert path in ALLOWED_FILES, path
    original = (ROOT / path).read_bytes()
    assert page.locator("#readerText").text_content().encode() == original, path
    assert page.locator("#readerGit").get_attribute("href") == REPO + path
    assert page.locator("#readerSize").inner_text() == f"{len(original):,} B"
    assert page.locator("#sourceReader").evaluate("""el => {
        const pane = el.querySelector('pre');
        return el.scrollWidth <= el.clientWidth+1 && pane.clientHeight>50
          && pane.scrollWidth<=pane.clientWidth+1 && el.scrollHeight<=el.clientHeight+1;
    }"""), path
    if download:
        with page.expect_download() as d:
            # Chromium throttles rapid consecutive downloads. Use a normal
            # press duration so we can verify the contents of every file.
            page.locator("#readerSave").click(delay=160)
        out = folder / Path(path).name
        d.value.save_as(out)
        assert d.value.suggested_filename == out.name and out.read_bytes() == original


def check_reader(page, folder, key, all_files=True):
    path = primary(key)
    page.locator("#sourceReader[open]").wait_for()
    check_file(page, folder, path, all_files)
    if key in MODELS and MODELS[key]["family"] == "nn":
        assert (
            page.locator("#readerMore")
            .get_attribute("href")
            .startswith("https://github.com/")
        )
        assert page.locator("#readerText .reader-mark").count() == 1
        if key.startswith("v11"):
            assert "yolo11-seg" in page.locator("#readerMore").get_attribute("href")
        kinds = page.locator("#readerTabs button").evaluate_all(
            "els=>els.map(x=>x.dataset.file)"
        )
        assert ("w4" in kinds) == (key in ("fast4", "v5w"))
        assert ("int8" in kinds) == (key in ("fast8", "v5q", "v11q"))
    elif key in ("max", "swiftbox", "nano", "pocket", "coco80"):
        weight = "swiftbox" if key == "max" else key
        assert (
            page.locator("#readerMore").get_attribute("href")
            == REPO + f"models/{weight}.sbx"
        )
    if all_files:
        for tab in page.locator("#readerTabs button").all()[1:]:
            path = tab.get_attribute("title")
            tab.click()
            check_file(page, folder, path, True)
    page.keyboard.press("Escape")
    page.locator("#sourceReader").wait_for(state="hidden")
    page.wait_for_url(lambda url: "#code-" not in url, wait_until="commit")


def inspect(browser, folder, origin, report, language):
    ctx = browser.new_context(
        locale=language,
        color_scheme="dark" if report else "light",
        viewport={"width": 320, "height": 730},
        has_touch=True,
    )
    if not origin:
        ctx.set_offline(True)
    page = ctx.new_page()
    page.set_default_timeout(10000)
    requests, errors = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: requests.append(r.url) if r.url.startswith("http") else None,
    )
    if report:
        url = origin + "benchmarks/" if origin else (REPORT / "index.html").as_uri()
        page.goto(url)
        page.locator("#modelA").wait_for()
        assert page.locator("#rankTable .open-code").count() == len(MODELS)
        for key in MODELS:
            page.locator(f'#rankTable a[href="#code-{key}"]').click()
            check_reader(page, folder, key)
            assert page.locator("#modelA").input_value() == "max"
            assert page.locator("#modelB").input_value() == "fast4"
        page.locator("#tasks [data-task=mask]").click()
        page.locator("#a .open-code").last.click()
        check_reader(page, folder, "swiftmask")
        page.locator("#modelA").select_option("duo")
        assert page.locator("#a .open-code").count() == 1
        assert page.locator("#a .open-code").get_attribute("href") == "#code-duo"
        assert (
            page.locator("#b .open-code").get_attribute("href")
            == "#code-" + page.locator("#modelB").input_value()
        )
        assert page.locator(
            ".read-links"
        ).evaluate_all("""els=>els.every(el=>
            el.getBoundingClientRect().top>=el.previousElementSibling.getBoundingClientRect().bottom)""")
    else:
        url = origin or (ROOT / "SwiftBox.html").as_uri()
        page.goto(url)
        page.locator("#variant:enabled").wait_for()
        assert not any(
            "/source.js" in u or ".cpp?" in u or ".c?" in u for u in requests
        )
        page.locator("#viewSource").tap()
        check_reader(page, folder, "swiftbox")
        page.locator("#compareTitle").click()
        links = page.locator("#compareRows a")
        assert links.count() == 16
        for link in links.all():
            key = link.get_attribute("href").removeprefix("#code-")
            link.click()
            check_reader(page, folder, key)
            assert page.locator("#variant").input_value() == "swiftbox"
            assert page.locator("#compare[open]").count() == 1
        page.locator("#compareTitle").click()
        page.locator("#variant").select_option("coco80")
        page.locator('#modelCode[href="#code-coco80"]').click()
        check_reader(page, folder, "coco80")
        page.locator("#maskTask").click()
        page.locator("#maskPart").click()
        check_reader(page, folder, "swiftmask")
        if origin:
            assert sum("/source.js" in u for u in requests) == 1
        page.goto(url + "?model=duo#code-duo")
        check_reader(page, folder, "duo", False)
        page.locator("#variant:enabled").wait_for()
        assert page.locator("#variant").input_value() == "duo"
        page.goto(url + "#code-__proto__")
        assert not page.locator("#sourceReader").is_visible()
    assert not errors, errors
    assert all(origin and u.startswith(origin) for u in requests), requests
    ctx.close()
    print(
        "PASS",
        language,
        "report" if report else "camera",
        "local site" if origin else "offline",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--origin", help="Local Jekyll demo URL ending with /swiftbox/")
    p.add_argument(
        "--engine", choices=["chromium", "webkit", "firefox"], default="chromium"
    )
    args = p.parse_args()
    if args.origin:
        assert urlsplit(args.origin).hostname in (
            "127.0.0.1",
            "localhost",
            "::1",
        ) and args.origin.endswith("/swiftbox/")
    ALLOWED_FILES = {
        str(f.relative_to(ROOT))
        for d in ("mini", "mask", "portable", "src", "benchmarks")
        for f in (ROOT / d).rglob("*")
        if f.is_file() and not f.is_symlink()
    }
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        opts = {}
        if args.engine == "chromium":
            opts["executable_path"] = shutil.which("google-chrome") or shutil.which(
                "chromium"
            )
        browser = getattr(pw, args.engine).launch(headless=True, **opts)
        for origin in ["", args.origin] if args.origin else [""]:
            inspect(browser, Path(tmp), origin, False, "zh-CN")
            inspect(browser, Path(tmp), origin, True, "en-US")
        browser.close()
