"""Check the two live Pareto charts against the frozen, full-precision numbers."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/benchmarks"
DATA = json.loads((REPORT / "results.json").read_bytes())
AXES = ("size", "cpu", "web", "p95", "fps", "rss")


def coordinate(model, task, axis):
    if axis == "size":
        return DATA["models"][model]["box" if task == "box" else "mask_cost"]["bytes"]
    timing = (
        DATA["timing"]["browser" if axis == "web" else "cpu"]
        .get(model, {})
        .get(task, {})
    )
    return timing.get({"cpu": "p50", "web": "p50", "rss": "peak_rss"}.get(axis, axis))


def expected(rows, axis):
    # Independent scan of the best score available at each cost. Retain exact ties.
    by_cost = defaultdict(list)
    for model, x, score in rows:
        if x and score is not None:
            by_cost[x].append((model, score))
    best = -1
    out = {}
    for x in sorted(by_cost, reverse=axis == "fps"):
        group = by_cost[x]
        peak = max(y for _, y in group)
        for k, y in group:
            out[k] = peak > best and y == peak
        best = max(peak, best)
    return out


def measurements(task, split, view, axis, metric):
    return [
        (r["model"], coordinate(r["model"], task, axis), r["metrics"].get(metric))
        for r in DATA["rows"]
        if (r["task"], r["split"], r["view"]) == (task, split, view)
    ]


def all_fronts(page):
    cases = []
    for task, split, view in sorted(
        {(r["task"], r["split"], r["view"]) for r in DATA["rows"]}
    ):
        metrics = next(
            r["metrics"]
            for r in DATA["rows"]
            if (r["task"], r["split"], r["view"]) == (task, split, view)
        )
        for metric in metrics:
            for axis in AXES:
                cases.append((task, split, view, axis, metric))
    for pos in range(0, len(cases), 128):
        subset = cases[pos : pos + 128]
        batches = [measurements(*c) for c in subset]
        actual = page.evaluate(
            """data=>data.map(([rows,high])=>Object.fromEntries(
            paretoPoints(rows.map(([key,x,y])=>({key,x,y})),high).map(p=>[p.key,p.front])))""",
            [(r, c[3] == "fps") for r, c in zip(batches, subset, strict=True)],
        )
        for c, r, front in zip(subset, batches, actual, strict=True):
            assert front == expected(r, c[3]), c
    assert page.evaluate("""()=>paretoPoints([[2,1],[2,1],[3,1],[2,0],[1,0],[0,1],[2,null]]
        .map(([x,y])=>({x,y}))).map(p=>p.front)""") == [True, True, False, False, True]
    print("OK", len(cases), "frontiers plus ties and missing measurements", flush=True)


def check(page, root, task, split, axis, metric, view="common"):
    rows = measurements(task, split, view, axis, metric)
    target = expected(rows, axis)
    actual = page.locator(root + " [data-point]").evaluate_all(
        "els=>Object.fromEntries(els.map(e=>[e.dataset.point,e.dataset.front==='true']))"
    )
    assert actual == target, (task, split, axis, metric, actual, target)
    assert page.locator(root + " svg").is_visible()
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    assert not page.locator(root).evaluate("el=>/NaN|Infinity/.test(el.innerHTML)")


def tap(page, root, key):
    node = page.locator(f'{root} [data-point="{key}"]')
    node.scroll_into_view_if_needed()
    r = node.bounding_box()
    page.touchscreen.tap(r["x"] + r["width"] / 2, r["y"] + r["height"] / 2)
    tip = page.locator(root + " .pc-tip")
    tip.wait_for()
    assert DATA["models"][key]["name"] in tip.inner_text(), tip.inner_text()


def exercise(browser, origin, full):
    ctx = browser.new_context(
        locale="zh-CN", viewport={"width": 390, "height": 844}, has_touch=True
    )
    page = ctx.new_page()
    page.set_default_timeout(10000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    fetched = []
    page.on("request", lambda r: fetched.append(r.url))
    page.goto(origin or (ROOT / "SwiftBox.html").as_uri())
    page.locator("#variant:enabled").wait_for()
    assert page.locator("#homePlot").bounding_box()["y"] < 180
    for task, dataset, metric in (
        ("box", "voc07", "AP50"),
        ("box", "coco", "AP"),
        ("mask", "voc07", "AP50"),
        ("mask", "coco", "AP"),
        ("mask", "ade", "mIoU"),
    ):
        page.locator("#homeDataset").select_option(f"{task}/{dataset}")
        for axis in ("size", "cpu", "web"):
            page.locator("#homeAxis").select_option(axis)
            check(page, "#homeChart", task, dataset, axis, metric)
    assert not any("/benchmarks/" in url or "/source.js" in url for url in fetched)
    page.locator("#homeAxis").select_option("size")
    tap(page, "#homeChart", "v11")
    assert page.locator("#variant").input_value() == "swiftbox"
    page.locator("#homeAxis").select_option("web")
    target = page.locator("#plotDetails").get_attribute("href")
    assert parse_qs(urlsplit(target).query) == {
        "a": ["max"],
        "b": ["v11"],
        "set": ["ade"],
        "scope": ["common"],
        "metric": ["mIoU"],
        "task": ["mask"],
        "axis": ["web"],
    }
    if origin:
        with page.expect_popup() as tab:
            page.locator("#plotDetails").tap()
        report = tab.value
        report.on("pageerror", lambda e: errors.append(str(e)))
    else:
        report = page
        report.goto((REPORT / "index.html").as_uri() + "?" + urlsplit(target).query)
    report.locator("#plotAxis").wait_for()
    assert report.locator("#pareto").bounding_box()["y"] < 360
    assert report.locator("#modelB").input_value() == "v11"
    check(report, "#chart", "mask", "ade", "web", "mIoU")
    report.locator('#rule a[href="#code-semantic"]').click()
    report.locator("#readerCopy:enabled").wait_for()
    assert (
        report.locator("#readerText").text_content()
        == (ROOT / "benchmarks/scenes.py").read_text()
    )
    report.keyboard.press("Escape")
    report.locator("#tasks [data-task=box]").click()
    report.locator("#dataset").select_option("voc07")
    report.locator("#rankMetric").select_option("AP50")
    for axis in AXES:
        report.locator("#plotAxis").select_option(axis)
        check(report, "#chart", "box", "voc07", axis, "AP50")
        if origin and axis != "size":
            assert parse_qs(urlsplit(report.url).query)["axis"] == [axis]
    report.locator("#plotAxis").select_option("size")
    tap(report, "#chart", "s10")
    assert report.locator("#modelA").input_value() == "s10"
    report.locator("#shortcuts [data-pick=fast]").click()
    assert report.locator("#modelB").input_value() == "fast"
    report.locator("#rankMetric").select_option("AP75")
    check(report, "#chart", "box", "voc07", "size", "AP75")
    if full:
        all_fronts(report)
    assert not errors, errors
    ctx.close()
    print(
        "PASS",
        "offline" if not origin else "site",
        "touch, filters, details, model choice",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", help="Local Jekyll URL ending with /swiftbox/")
    parser.add_argument(
        "--engine", choices=["chromium", "webkit", "firefox"], default="chromium"
    )
    args = parser.parse_args()
    if args.origin:
        assert urlsplit(args.origin).hostname in (
            "localhost",
            "127.0.0.1",
            "::1",
        ) and args.origin.endswith("/swiftbox/")
    with sync_playwright() as pw:
        opts = {}
        if args.engine == "chromium":
            opts["executable_path"] = shutil.which("google-chrome") or shutil.which(
                "chromium"
            )
        browser = getattr(pw, args.engine).launch(headless=True, **opts)
        exercise(browser, None, args.engine == "chromium")
        if args.origin:
            exercise(browser, args.origin, False)
        browser.close()
