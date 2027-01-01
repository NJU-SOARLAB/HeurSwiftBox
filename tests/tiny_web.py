"""Test the pocket-size HTML files with all network access disabled."""

from pathlib import Path
import shutil, time, sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tiny"


def wait(page, expression):
    limit = time.monotonic() + 8
    while time.monotonic() < limit:
        if page.evaluate(expression):
            return
        page.wait_for_timeout(30)
    raise AssertionError((expression, page.locator("body").inner_text()))


with sync_playwright() as api:
    browser = api.chromium.launch(
        executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
        args=[
            "--disable-background-networking",
            "--disable-sync",
            "--use-fake-device-for-media-stream",
            "--use-fake-ui-for-media-stream",
        ],
        headless=True,
    )
    for locale, key, language in [
        ("zh-CN", "c100", "zh"),
        ("en-US", "c100", "en"),
        ("zh-CN", "pin", "zh"),
        ("en-US", "pin", "en"),
        ("zh-CN", "seed", "zh"),
        ("en-US", "s10", "en"),
        ("zh-CN", "s10", "zh"),
        ("en-US", "duo", "en"),
        ("zh-CN", "duo", "zh"),
        ("en-US", "weave", "en"),
        ("zh-TW", "weave", "zh"),
        ("de-DE", "seed", "en"),
    ]:
        page = browser.new_page(
            locale=locale,
            viewport={"width": 320, "height": 720},
            is_mobile=True,
            has_touch=True,
        )
        events = []
        faults = []
        page.on("pageerror", lambda e: faults.append(str(e)))
        page.on(
            "request",
            lambda r: events.append(r.url) if r.url.startswith("http") else None,
        )
        page.context.set_offline(True)
        f = folder / (key + ".html")
        page.goto(f.resolve().as_uri())
        wait(page, "!K.disabled")
        assert page.evaluate("document.documentElement.lang") == language
        link = page.locator("#G")
        assert link.get_attribute("href") == (
            f"https://www.soar-lab.org/swiftbox/?model={key}#code-{key}"
        )
        assert ("源码" in link.inner_text()) == (language == "zh")
        assert str(f.stat().st_size) in page.locator("body").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        top1 = page.locator("#L").bounding_box()
        top2 = page.locator("#K").bounding_box()
        assert abs(top1["y"] - top2["y"]) < 18
        page.locator("#P").set_input_files(ROOT / "examples/cyclist.webp")
        wait(page, "!C.hidden&&C.height===Math.round(C.width*604/960)")
        if key == "c100":
            assert (
                "定位不可靠" in page.locator("#N").inner_text()
                if language == "zh"
                else "false alarms" in page.locator("#N").inner_text()
            )
            original = page.locator("#Z").inner_text()
            assert page.evaluate("Number(O.value)===.9")
            page.evaluate("R.dispatchEvent(new Event('input'))")
            assert page.locator("#Z").inner_text() == original
        if key == "weave":
            assert ("自行车" if language == "zh" else "bike") in page.locator(
                "#Z"
            ).inner_text()
        if key in ("s10", "duo"):
            assert ("自行车" if language == "zh" else "bike") in page.locator(
                "#Z"
            ).inner_text()
            assert page.evaluate("Number(O.value)") == (0.20 if key == "s10" else 0.21)
        page.evaluate("R.value=5;R.dispatchEvent(new Event('input'))")
        assert page.evaluate("Number(O.value)===.05&&Z.textContent.length>0")
        if key == "duo":
            assert f.stat().st_size < 20000
            assert page.locator("#D").inner_text() == (
                "显示分割" if language == "zh" else "Show masks"
            )
            assert page.evaluate("""() => {
              const masks=C.toDataURL(), first=Z.textContent;
              M.click();
              const boxes=C.toDataURL();
              M.click();
              return M.checked&&first===Z.textContent&&boxes!==masks&&C.toDataURL()===masks;
            }""")
        page.locator("#K").click()
        wait(
            page,
            "V.srcObject!==null&&V.readyState>=2&&C.height!==Math.round(C.width*604/960)",
        )
        page.evaluate("window.track=V.srcObject.getVideoTracks()[0]")
        page.locator("#K").click()
        wait(page, "track.readyState==='ended'&&!V.srcObject")
        page.locator("#P").set_input_files(ROOT / "examples/cat.png")
        wait(page, "C.height===Math.round(C.width*300/451)")
        assert not events and not faults, (events, faults)
        print(
            "PASS",
            key,
            locale,
            f.stat().st_size,
            "bytes, offline photo and simulated camera",
        )
        page.close()
    browser.close()
