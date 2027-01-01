"""Exercise the offline instance-mask UI, independent of the camera hardware."""

import argparse, json, shutil, tempfile
from pathlib import Path
from PIL import Image
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def download(page, selector, folder):
    with page.expect_download() as dl:
        page.locator(selector).click()
    dest = folder / dl.value.suggested_filename
    dl.value.save_as(dest)
    if dest.suffix == ".json":
        return json.loads(dest.read_text())
    with Image.open(dest) as image:
        return np.array(image)


def ready(page):
    page.wait_for_function(
        "()=>!document.getElementById('error').hidden || (state.ready && !state.busy && !maskEditor.pending)"
    )
    assert not page.locator("#error").is_visible(), page.locator(
        "#message"
    ).text_content()


def stroke(page, from_xy, to_xy):
    rect = page.locator("#canvas").bounding_box()
    w, h = page.evaluate("[canvas.width,canvas.height]")
    ratio = min(rect["width"] / w, rect["height"] / h)

    def pt(xy):
        return (
            rect["x"] + rect["width"] / 2 + (xy[0] - 0.5) * w * ratio,
            rect["y"] + rect["height"] / 2 + (xy[1] - 0.5) * h * ratio,
        )

    page.mouse.move(*pt(from_xy))
    page.mouse.down()
    page.mouse.move(*pt(to_xy), steps=10)
    page.mouse.up()
    ready(page)


def run(path, folder):
    browser = next(
        (
            shutil.which(key)
            for key in ("google-chrome", "chromium", "chromium-browser")
            if shutil.which(key)
        ),
        None,
    )
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(
            executable_path=browser, headless=True, args=["--no-sandbox"]
        )
        for lang, width in (("zh-CN", 320), ("en-US", 390), ("en-US", 1280)):
            page = chrome.new_page(
                locale=lang,
                viewport={"width": width, "height": 850},
                is_mobile=width < 600,
                has_touch=width < 600,
                accept_downloads=True,
            )
            errors = []
            remote = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on(
                "request",
                lambda req: (
                    remote.append(req.url) if req.url.startswith("http") else None
                ),
            )
            page.goto(path.resolve().as_uri() + "?task=segment")
            ready(page)
            assert page.locator("#maskTask").get_attribute("aria-pressed") == "true"
            assert (
                page.locator("#benchLink")
                .get_attribute("href")
                .endswith("?task=mask&a=max")
            )
            assert page.locator("#maskPick option").count() >= 2
            assert page.locator("#maskBadge").inner_text() == "+999 B"
            assert page.evaluate(
                "variants.swiftbox.maskAP.every(x=>byId('maskScore').textContent.includes(x))"
            )
            assert page.locator("#combined").inner_text().count("1,512 B") >= 1
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            obj = download(page, "#json", folder)
            assert obj["task"] == "segment" and len(obj["instances"]) == len(
                obj["boxes"]
            )
            assert min(obj["maskRaster"]) >= 320
            for entry in obj["instances"]:
                x, y, a, b = entry["crop"]
                assert sum(entry["counts"]) == a * b
            png = download(page, "#maskPNG", folder)
            x, y, a, b = obj["instances"][0]["crop"]
            alpha = download(page, "#cutoutPNG", folder)[:, :, 3]
            assert alpha.shape == (b, a)
            assert 0 < alpha.sum() < a * b * 255
            np.testing.assert_array_equal(alpha, png[y : y + b, x : x + a, 0])
            runs = np.asarray(obj["instances"][0]["counts"])
            bits = np.repeat(np.arange(len(runs)) % 2, runs).reshape(b, a)
            np.testing.assert_array_equal(bits, alpha // 255)
            page.locator("#addBox").click()
            stroke(page, (0.17, 0.14), (0.72, 0.84))
            manual = download(page, "#json", folder)
            assert manual["instances"][-1]["manual"]
            pos = manual["instances"][-1]["crop"]
            assert np.allclose(
                pos, [0.17 * 960, 0.14 * 604, 0.55 * 960, 0.70 * 604], atol=5
            ), pos
            page.locator("#drop").click()
            stroke(page, (0.4, 0.5), (0.48, 0.5))
            erased = download(page, "#maskPNG", folder)
            assert erased[302, 422, 0] == 0
            page.locator("#keep").click()
            stroke(page, (0.4, 0.5), (0.48, 0.5))
            kept = download(page, "#maskPNG", folder)
            assert kept[302, 422, 0] == 255
            page.locator("#undoMask").click()
            ready(page)
            np.testing.assert_array_equal(erased, download(page, "#maskPNG", folder))
            page.locator("#language").click()
            ready(page)
            assert page.locator("#maskPick option").count() == len(manual["instances"])
            page.locator("#removeBox").click()
            assert page.locator("#maskPick option").count() == len(obj["instances"])
            page.locator("#boxesTask").click()
            ready(page)
            assert page.locator("#maskTools").is_hidden()
            assert "instances" not in download(page, "#json", folder)
            page.locator("#maskTask").click()
            page.locator("#file").set_input_files(str(ROOT / "examples/cat.png"))
            page.wait_for_function("()=>state.width!==960")
            ready(page)
            page.locator("#addBox").click()
            stroke(page, (0.15, 0.12), (0.74, 0.82))
            manual = download(page, "#json", folder)
            assert (
                min(manual["maskRaster"]) >= 320 and manual["instances"][-1]["manual"]
            )
            page.goto(path.resolve().as_uri() + "?model=s10&task=segment")
            ready(page)
            assert page.evaluate(
                """modelName==='s10' && state.rasters[0].join()==='512,384' &&
                   !byId('maskScore').hidden && variants.s10.maskAP.every(
                     x=>byId('maskScore').textContent.includes(x)) &&
                   byId('sharedScore').textContent.includes(variants.s10.webShared)"""
            )
            assert page.evaluate("""() => {
              const includes=(id,n)=>byId(id).textContent.includes(fmt(n)+' B');
              return includes('totalCodeBytes',variants.s10.cbytes+maskProgram.cbytes)
                 &&includes('totalEngineBytes',engine.codeBytes+maskProgram.wbytes)
                 &&byId('quick').textContent.includes('Duo');
            }""")
            page.evaluate(
                "byId('cut').value=15;byId('cut').dispatchEvent(new Event('input'))"
            )
            ready(page)
            obj = download(page, "#json", folder)
            assert obj["model"] == "s10" and len(obj["instances"]) > 0
            assert all(
                sum(e["counts"]) == e["crop"][2] * e["crop"][3]
                for e in obj["instances"]
            )
            page.locator("#quick").click()
            page.wait_for_function("()=>modelName==='duo'")
            ready(page)
            assert page.evaluate("""() => {
              const a=variants.duo,includes=(id,n)=>byId(id).textContent.includes(fmt(n)+' B');
              return a.bundled&&a.cbytes<10000&&a.wbytes<10000&&engine.maskAsset===a.wasm&&
                byId('maskCost').hidden&&byId('byteDetails').textContent.includes('Duo')&&
                !byId('maskScore').hidden&&a.maskAP.every(m=>byId('maskScore').textContent.includes(m))&&
                includes('totalCodeBytes',a.cbytes)&&includes('totalEngineBytes',a.wbytes)&&
                byId('maskCodeBytes').hidden&&byId('downloadCode').download==='duomask.c';
            }""")
            page.evaluate(
                "byId('cut').value=15;byId('cut').dispatchEvent(new Event('input'))"
            )
            ready(page)
            duo = download(page, "#json", folder)
            assert duo["model"] == "duo" and len(duo["instances"]) > 0
            assert any(len(obj["counts"]) > 2 for obj in duo["instances"])
            # Simulate a browser without SIMD. The fallback must produce the
            # same boxes and the same crop masks on the same photo.
            page.add_init_script("WebAssembly.validate=()=>false")
            page.goto(path.resolve().as_uri() + "?model=duo&task=segment")
            ready(page)
            assert page.evaluate("""engine.scalar&&engine.maskAsset===variants.duo.scalar&&
               engine.codeBytes===base64(variants.duo.scalar).length&&
               byId('downloadWasm').download==='duomask-scalar.wasm'&&
               byId('totalEngineBytes').textContent.includes(fmt(engine.codeBytes)+' B')""")
            page.evaluate(
                "byId('cut').value=15;byId('cut').dispatchEvent(new Event('input'))"
            )
            ready(page)
            fallback = download(page, "#json", folder)
            assert (
                duo["boxes"] == fallback["boxes"]
                and duo["instances"] == fallback["instances"]
            )
            page.goto(path.resolve().as_uri() + "?model=s10&task=segment")
            ready(page)
            assert page.evaluate(
                "engine.scalar&&byId('downloadWasm').download==='s10-scalar.wasm'"
            )
            page.evaluate(
                "byId('cut').value=15;byId('cut').dispatchEvent(new Event('input'))"
            )
            ready(page)
            fallback = download(page, "#json", folder)
            assert (
                obj["boxes"] == fallback["boxes"]
                and obj["instances"] == fallback["instances"]
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not remote and not errors, (remote, errors)
            print(
                "PASS",
                lang,
                width,
                "px, masks, box, strokes, undo, PNG, RLE and offline assets",
            )
            page.close()
        chrome.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("page", nargs="?", type=Path, default=ROOT / "SwiftBox.html")
    with tempfile.TemporaryDirectory() as temp:
        run(ap.parse_args().page, Path(temp))
