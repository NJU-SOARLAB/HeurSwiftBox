"""Exercise the published comparison page and check its downloads, including offline use."""

import argparse
import csv
import json
import shutil
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/benchmarks"
HOST = "https://benchmark.invalid/swiftbox/benchmarks/"
BOOTSTRAP = {
    "fast4": 0.45778308934206197,
    "max": 0.4473515630682499,
    "s10": 0.26248184532346935,
}


def files(root, draft):
    data = json.loads((root / "results.json").read_bytes())
    assert draft == data["partial"]
    with (root / "classes.csv").open(encoding="utf-8-sig") as f:
        classes = list(csv.DictReader(f))
    with (root / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(data["rows"])
    assert len(classes) == sum(d["scope"] for d in data["rows"])
    keys = ("model", "task", "split", "view")
    packed_classes = iter(classes)
    assert len({tuple(row[k] for k in keys) for row in rows}) == len(rows)
    for csv_row, raw in zip(rows, data["rows"], strict=True):
        assert csv_row["dataset_name"] == data["dataset_names"][raw["split"]]
        assert (
            all(csv_row[k] == raw[k] for k in keys) and int(csv_row["gt"]) == raw["gt"]
        )
        for k, n in raw["metrics"].items():
            if n is not None:
                assert abs(float(csv_row[k]) - n) < 1.0e-9
        for record in raw["by_class"]:
            c = next(packed_classes)
            assert all(c[k] == raw[k] for k in keys)
            assert c["label"] == record["label"] and int(c["gt"]) == record["gt"]
            for k, n in record["metrics"].items():
                assert (float(c[k]) if c[k] else None) == n
            if "curve" in raw:
                assert int(c["tp_at_025"]) == record["tp"]
                assert int(c["fp_at_025"]) == record["fp"]
                assert int(c["fn_at_025"]) == record["gt"] - record["tp"]
        if (
            raw["task"] == "box"
            and raw["split"] == "voc07"
            and raw["model"] in BOOTSTRAP
        ):
            assert abs(BOOTSTRAP[raw["model"]] - raw["metrics"]["AP50"]) <= 1e-9
    assert data["models"]["c100"]["source_bytes"] == 100
    assert (
        data["models"]["duo"]["mask_cost"]["bytes"]
        == data["models"]["duo"]["box"]["bytes"]
        == 9730
    )
    assert data["models"]["s10"]["mask_cost"]["bytes"] == 9789 + 1512
    assert data["models"]["pin"]["native_text"]["bytes"] == 100
    for name in ("fast4", "fast8", "fast"):
        assert data["models"][name]["conv_parameters"] == 240301
        assert data["models"][name]["conv_macs"] == 121491744
    assert data["models"]["v2"]["convolutions"] == 79
    assert (
        min(m["box"]["bytes"] for m in data["models"].values() if m["family"] == "nn")
        == 178424
    )
    assert (
        min(
            m["mask_cost"]["bytes"]
            for m in data["models"].values()
            if m["family"] == "nn" and m["mask"]
        )
        == 1076473
    )
    if not draft:
        assert len(data["models"]) == 27 and len(rows) == 1253
        assert sum(m["family"] == "swift" for m in data["models"].values()) == 17
        assert sum(m["mask"] for m in data["models"].values()) == 22
        assert len(data["splits"]) == 32
        assert sum(v["images"] for v in data["audit"]["splits"].values()) == 88066
        assert data["audit"]["distinct"] == 87950
        assert len(data["bootstrap"]["groups"]) == 10
        assert data["bootstrap"]["draws"] == 2000
        for item in rows:
            if item["split"] in ("voc07", "coco", "rem"):
                key = "-".join(item[k] for k in ("split", "task", "view"))
                point, low, high = data["bootstrap"]["groups"][key]["scores"][
                    item["model"]
                ]
                assert [point, low, high] == [
                    float(item[k]) for k in ("AP50", "AP50_lo95", "AP50_hi95")
                ]
            else:
                assert not item["AP50_lo95"] and not item["AP50_hi95"]
        for row in rows:
            assert row["cpu_fps"] and (row["model"] == "v2" or row["browser_fps"])
            if row["model"] == "v2":
                assert not row["browser_shared_runtime_bytes"]
            else:
                size = int(row["browser_shared_runtime_bytes"])
                assert (size > 0) == (row["family"] == "nn")
            assert bool(row["conv_macs"]) == (row["family"] == "nn")
        assert all(
            len(group["photos"]) == 64 for group in data["timing"]["browser"].values()
        )
        assert len(data["timing"]["browser"]) == 26
        for record in data["timing"]["browser"].values():
            for task in ("box", "mask"):
                if task not in record:
                    continue
                assert (
                    record[task]["linear_bytes"]
                    == sum(record[task]["linear_memories"])
                    > 0
                )
    return data


def verify_packed_data(page, data):
    # Read what JS actually decoded, including absent labels, true zeros,
    # thresholds and metrics that would round differently with fewer decimals.
    output = page.evaluate("""() => JSON.stringify(D.rows.map((r) => [
        r.curve || null, r.at25 || null, r.per.map((c) => [
          names[c[0]], c[1], ...Object.keys(r.metrics).map(k => c[D.metrics.indexOf(k)+2])
        ])
    ]))""")
    for row, (curve, counts, items) in zip(
        data["rows"], json.loads(output), strict=True
    ):
        assert row.get("curve") == curve
        if curve:
            assert counts == [[c["tp"], c["fp"]] for c in row["by_class"]]
        else:
            assert counts is None
        for label, packed in zip(row["by_class"], items, strict=True):
            expected = [
                label["label"],
                label["gt"],
                *(label["metrics"][k] for k in row["metrics"]),
            ]
            assert packed == expected, (row["model"], row["split"], label["label"])
    print("OK all class scores and threshold counts", flush=True)


def check_width(page):
    issues = page.evaluate("""() => {
      const all=[...document.querySelectorAll('section,table,td,th,select,.side,.numbers,.choice,.mini,.legend,.gap-main,.scope,.class-count,button,.bar,.caption,.card-stats strong')];
      const errors=all.filter(el=>{
        const rect=el.getBoundingClientRect();
        return rect.width>0&&(rect.right>innerWidth+1||rect.left< -1 || (el.tagName!=='SELECT'&&el.scrollWidth>el.clientWidth+3))
      }).map(el=>[el.tagName,el.id,el.className,el.textContent.substring(0,35),el.clientWidth,el.scrollWidth]);
      return [innerWidth,document.body.scrollWidth,document.documentElement.scrollWidth,errors.slice(0,4)]
    }""")
    assert issues[0] == issues[1] == issues[2] and not issues[3], issues


def check_ui(browser, root, data, width, locale, scheme, offline=False):
    ctx = browser.new_context(
        viewport={"width": width, "height": 850},
        locale=locale,
        color_scheme=scheme,
        service_workers="block",
        accept_downloads=True,
    )
    errors = []

    def on_route(route):
        req = route.request
        path = urlsplit(req.url)
        if offline and path.scheme == "file":
            route.continue_()
            return
        if not req.url.startswith(HOST):
            errors.append("Unexpected network access " + req.url)
            route.abort()
            return
        filename = Path(path.path).name if not path.path.endswith("/") else "index.html"
        if filename not in ("index.html", "classes.csv", "summary.csv", "results.json"):
            errors.append(req.url)
            route.abort()
            return
        route.fulfill(path=str(root / filename))

    ctx.route("**/*", on_route)
    page = ctx.new_page()
    page.set_default_timeout(18000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "console",
        lambda event: (
            errors.append(event.text[:140]) if event.type == "error" else None
        ),
    )
    base = (root / "index.html").resolve().as_uri() if offline else HOST
    page.goto(base)
    loc = page.locator
    assert not errors, errors
    if width == 390:
        verify_packed_data(page, data)
    zh = locale.startswith(("zh", "yue", "cmn"))
    assert page.get_attribute("html", "lang") == ("zh-CN" if zh else "en")
    assert (
        loc("#modelA").input_value() == "max"
        and loc("#modelB").input_value() == "fast4"
    )
    assert "44.74%" in loc("#a").inner_text() and "45.78%" in loc("#b").inner_text()
    assert "72,824" in loc("#a").inner_text() and "178,424" in loc("#b").inner_text()
    assert "−1.04" in loc("#gap").inner_text() and "2.45" in loc("#gap").inner_text()
    assert loc("#intervals tbody tr").count() == 3
    assert "−2.33" in loc("#intervals").inner_text()
    if not data["partial"] and width in (320, 390, 1120):
        loc("#setGroup").select_option("dawn")
        assert loc("#setTable tr[data-set]").count() == 4
        assert "group=dawn" in page.url
        loc("#setGroup").select_option("odinw")
        assert loc("#setTable tr[data-set]").count() == 3
        loc("#setTable [data-set=vehicles] .visit").click()
        assert "126" in loc("#rule").inner_text() and "63" in loc("#rule").inner_text()
        assert not loc("#intervals").is_visible()
        loc("#dataset").select_option("cub")
        assert not loc("#operating").is_visible()
        assert "mIoU" in loc("#quality").inner_text()
        assert "29" in loc("#setGroup option").first.inner_text()
        loc("#dataset").select_option("voc07")
        assert loc("#setGroup").input_value() == "all"
        check_width(page)
    assert loc("#limit").input_value() == "10000" and "S10" in loc("#best").inner_text()
    loc("#limit").select_option("100")
    assert "167 B" in loc("#best").inner_text() and loc("#best button").count() == 0
    loc("#basis").select_option("source")
    assert loc("#best button").get_attribute("data-best") == "c100"
    assert "100 B" in loc("#best").inner_text()
    assert "FastestDet" not in loc("#rankTable").inner_text()
    check_width(page)
    loc("#basis").select_option("gzip")
    assert "FastestDet" in loc("#rankTable").inner_text()
    loc("#basis").select_option("bytes")
    if not data["partial"]:
        for size, winner in [("1000", "seed"), ("5000", "sweep")]:
            loc("#limit").select_option(size)
            assert loc("#best button").get_attribute("data-best") == winner
        loc("#basis").select_option("source")
        for size, winner in [("1000", "grain"), ("5000", "weave")]:
            loc("#limit").select_option(size)
            assert loc("#best button").get_attribute("data-best") == winner
        loc("#basis").select_option("bytes")
    loc("#limit").select_option("100000")
    assert loc("#best button").get_attribute("data-best") == "max"
    loc("#limit").select_option("10000")
    check_width(page)
    loc("#lang").click()
    assert page.get_attribute("html", "lang") == ("en" if zh else "zh-CN")
    check_width(page)
    loc("#lang").click()
    loc("#shortcuts button").nth(1).click()
    assert loc("#modelB").input_value() == "v1"
    loc("#shortcuts button").first.click()
    assert loc("#modelB").input_value() == "fast4"
    p = loc("#diagnostic").inner_text()
    loc("#classMetric").select_option("fp")
    fixed = loc("#classTable").inner_text()
    assert "0.25" in loc("#classHint").inner_text() and "%" not in fixed
    loc("#setMetric").select_option("f1")
    set_f1 = loc("#setTable tr.active td.a").inner_text()
    ap = loc("#quality").inner_text()
    dot = loc("#profile svg circle").first.get_attribute("cx")
    loc("#cut").fill("72")
    assert (
        "0.72" in loc("#cutNum").inner_text() and p != loc("#diagnostic").inner_text()
    )
    assert ap == loc("#quality").inner_text()
    assert fixed == loc("#classTable").inner_text()
    loc("#classMetric").select_option("fn")
    assert loc("#classTable").inner_text() != fixed
    loc("#classMetric").select_option("AP50")
    assert not loc("#classHint").is_visible()
    assert loc("#setTable tr.active td.a").inner_text() != set_f1
    assert dot != loc("#profile svg circle").first.get_attribute("cx")
    loc("#reset").click()
    assert loc("#setTable tr.active td.a").inner_text() == set_f1
    loc("#setMetric").select_option("AP")
    assert loc("#setTable tr.active td.a").inner_text() == "—"
    loc("#setMetric").select_option("main")
    assert loc("#diagnostic").inner_text() == p
    loc("#setTable [data-set=coco] .visit").click()
    assert loc("#dataset").input_value() == "coco"
    if not data["partial"]:
        assert "−11.48" in loc("#intervals").inner_text()
        assert "−8.93" in loc("#intervals").inner_text()
        loc("#classMetric").select_option("AR100")
        assert loc("#classMetric").input_value() == "AR100"
        check_width(page)
    assert "17.56%" in loc("#a").inner_text() and "27.81%" in loc("#b").inner_text()
    assert loc("#quality tbody tr").count() == 12
    loc("#rankMetric").select_option("APs")
    assert loc("#rankTable tbody tr").count() == loc("#modelA option").count()
    loc("#rankMetric").select_option("AP50")
    if not data["partial"] and width == 390:
        for order, engine in (("browser", "browser"), ("time", "cpu")):
            loc("#order").select_option(order)
            order_keys = loc("#rankTable [data-key]").evaluate_all(
                "all=>all.map(b=>b.dataset.key)"
            )
            times = [
                data["timing"][engine]
                .get(k, {})
                .get("box", {})
                .get("p50", float("inf"))
                for k in order_keys
            ]
            assert times == sorted(times)
            if engine == "browser":
                assert (
                    order_keys[-1] == "v2"
                    and "Web" in loc("#rankTable thead").inner_text()
                )
    loc("#order").select_option("size")
    loc("#moreClasses").click()
    assert loc("#classTable tbody tr").count() == 20
    loc("#classMetric").select_option("AP75")
    loc("#classOrder").select_option("gt")
    if not data["partial"] or loc("#modelA option[value=coco80]").count() == 1:
        loc("#scope").select_option("full")
        assert loc("#modelA").input_value() == "coco80"
        assert loc("#modelA option[value=max]").count() == 0
        assert loc("#moreClasses").is_visible()
        loc("#moreClasses").click()
        assert loc("#classTable tbody tr").count() == 80
        check_width(page)
        loc("#scope").select_option("common")
        assert loc("#modelA").input_value() == "max"
    loc("#dataset").select_option("voc07")
    loc("#modelA").select_option("duo")
    loc("#tasks [data-task=mask]").click()
    assert loc("#modelB").input_value() == "v5w"
    assert "18.06%" in loc("#a").inner_text()
    assert "9,730" in loc("#a").inner_text()
    assert "61.28%" in loc("#b").inner_text()
    assert "Duo" in loc("#best").inner_text()
    loc("#shortcuts button").nth(1).click()
    assert loc("#modelB").input_value() == "v5"
    check_width(page)
    loc("#modelB").select_option("v11")
    check_width(page)
    loc("#modelA").select_option("v11")
    assert loc("#modelB").input_value() == "duo"
    loc("#modelA").select_option("s10")
    loc("#modelB").select_option("v11q")
    loc("#dataset").select_option("pets")
    assert not loc("#operating").is_visible()
    assert "mIoU" in loc("#quality").inner_text() and "54.43%" in loc("#a").inner_text()
    check_width(page)
    loc("#dataset").select_option("ade")
    assert "Dice" in loc("#quality").inner_text()
    assert loc("#classTable tbody tr").count() == 11
    if not offline:
        url = page.url
        page.reload()
        assert page.url == url and loc("#dataset").input_value() == "ade"
        assert loc("#modelB").input_value() == "v11q"
    loc("#tasks [data-task=box]").click()
    assert loc("#operating").is_visible()
    if width == 390 and not offline:
        for i, f in enumerate(("summary.csv", "classes.csv", "results.json")):
            anchor = loc("#downloads a").nth(i)
            assert (
                anchor.get_attribute("href") == "./" + f
                and anchor.get_attribute("download") is not None
            )
    if width in (320, 390, 1120):
        for task in ("mask", "box"):
            loc(f"#tasks [data-task={task}]").click()
            all_sets = loc("#dataset option").evaluate_all(
                "items=>items.map(x=>x.value)"
            )
            if not data["partial"]:
                assert len(all_sets) == (11 if task == "mask" else 29)
            for s in all_sets:
                loc("#dataset").select_option(s)
                assert loc("#setTable tr.active").count() == 1
                assert loc("#dataset").input_value() == s
                if not data["partial"]:
                    assert loc("#intervals").is_visible() == (
                        s in ("voc07", "coco", "rem")
                    )
                assert "NaN" not in page.locator("body").inner_text()
                check_width(page)
    if not data["partial"]:
        page.goto(base + "?task=mask&set=coco&scope=full&a=coco80&b=v5w&cut=93")
        assert (
            loc("#cut").input_value() == "93" and loc("#scope").input_value() == "full"
        )
        assert (
            loc("#modelA").input_value() == "coco80"
            and loc("#modelB").input_value() == "v5w"
        )
    if width == 390:
        for task in ("box", "mask"):
            page.goto(base + "?set=voc07&task=" + task)
            available = {
                item["model"]: item
                for item in data["rows"]
                if item["task"] == task and item["split"] == "voc07"
            }
            assert loc("#modelA option").count() == len(available)
            for model, result in available.items():
                loc("#modelA").select_option(model)
                assert loc("#modelB").input_value() != model
                info = data["models"][model]
                size = info["mask_cost" if task == "mask" else "box"]["bytes"]
                text = loc("#a").inner_text()
                assert f"{size:,}" in text, (model, text)
                assert f"{result['metrics']['AP50']:.2%}" in text, (model, text)
                assert loc("#intervals").is_visible()
                check_width(page)
            print("OK all", len(available), task, "selectors", flush=True)
    assert not errors, errors
    print(
        "OK", locale, scheme, width, "file" if offline else "local origin", flush=True
    )
    ctx.close()


def downloads(browser, root, origin):
    # Chromium launches native download requests outside page routing.
    # Exercise a real local Jekyll origin so the intercepted fixture cannot mask a bad link.
    url = urlsplit(origin)
    assert url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
    ctx = browser.new_context(accept_downloads=True)
    for i, f in enumerate(
        ("summary.csv", "classes.csv", "results.json", "HeurSwiftBox-Benchmarks.zip")
    ):
        page = ctx.new_page()
        page.goto(origin)
        with page.expect_download() as item:
            page.locator("#downloads a").nth(i).click()
        download = item.value
        assert download.suggested_filename == f and not download.failure()
        if f.endswith(".zip"):
            with ZipFile(download.path()) as z:
                prefix = "HeurSwiftBox-Benchmarks/"
                items = z.read(prefix + "SHA256SUMS").decode().splitlines()
                assert len(items) == 4
                for line in items:
                    checksum, filename = line.split()
                    content = z.read(prefix + filename)
                    assert sha256(content).hexdigest() == checksum
                    assert content == (root / filename).read_bytes()
        else:
            assert download.path().read_bytes() == (root / f).read_bytes()
        print("Downloaded and verified", f)
        page.close()
    ctx.close()


def camera_link(browser, origin, draft):
    """Open the adjacent real build, checking both the request path and model selection."""
    # The report must be discoverable even when the detector cannot start.
    static = browser.new_page(
        java_script_enabled=False, viewport={"width": 320, "height": 640}
    )
    static.goto(urljoin(origin, "../"))
    link = static.locator("header").get_by_role("link", name="Benchmark")
    assert link.is_visible() and not static.locator("#footprint").is_visible()
    assert static.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    assert link.get_attribute("href") == "https://www.soar-lab.org/swiftbox/benchmarks/"
    static.close()

    # Before the first successful load, use the model requested in the URL.
    failed = browser.new_page(viewport={"width": 390, "height": 844}, locale="en-US")
    failed.route("**/*.wasm*", lambda route: route.abort())
    failed.goto(urljoin(origin, "../?model=duo&task=segment"))
    failed.locator("#error").wait_for()
    link = failed.locator("header").get_by_role("link", name="Benchmark")
    assert link.is_visible() and link.get_attribute("href").endswith("?task=mask&a=duo")
    failed.close()

    ctx = browser.new_context(viewport={"width": 390, "height": 844}, locale="zh-CN")
    page = ctx.new_page()
    fetched = []
    page.on("request", lambda req: fetched.append(req.url))
    page.goto(urljoin(origin, "../?model=fold"))
    page.locator("#variant:enabled").wait_for(timeout=120000)
    assert page.locator("#variant").input_value() == "fold"
    link = page.locator("#benchLink")
    assert link.get_attribute("href").endswith("?task=box&a=fold")
    assert all("/benchmarks/" not in url and ".onnx" not in url for url in fetched)
    if not draft:
        page.locator("#about > summary").click()
        assert page.locator("#sharedScore").is_visible()
        assert "AP50 1.52%" in page.locator("#sharedScore").inner_text()
    with page.expect_popup() as popup:
        link.click()
    report = popup.value
    report.wait_for_load_state()
    assert report.locator("#modelA").input_value() == "fold"
    assert "10.94%" in report.locator("#a").inner_text()
    ctx.close()
    print("OK camera link and on-demand loading", flush=True)


def check_static(browser, root, draft):
    ctx = browser.new_context(
        java_script_enabled=False, viewport={"width": 320, "height": 750}
    )
    page = ctx.new_page()
    page.goto((root / "index.html").resolve().as_uri())
    section = page.locator(".static-data")
    assert section.is_visible() and not page.locator("#compare").is_visible()
    body = section.inner_text()
    assert "44.74%" in body and "45.78%" in body and "18.06%" in body
    if not draft:
        assert section.locator("tbody tr").count() == 40
    assert section.bounding_box()["width"] <= 320
    ctx.close()
    print("OK static fallback without JavaScript", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=REPORT)
    p.add_argument("--draft", action="store_true")
    p.add_argument(
        "--engine", choices=["chromium", "firefox", "webkit"], default="chromium"
    )
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--origin", help="Check real downloads against a local Jekyll build")
    args = p.parse_args()
    data = files(args.root, args.draft)
    if args.data_only:
        return
    executable = shutil.which("google-chrome") or shutil.which("chromium")
    with sync_playwright() as pw:
        browser = getattr(pw, args.engine).launch(
            headless=True,
            **(
                {"executable_path": executable, "args": ["--disable-gpu"]}
                if args.engine == "chromium"
                else {}
            ),
        )
        print(args.engine, browser.version, flush=True)
        for width, lang, scheme in [
            (320, "en-US", "dark"),
            (390, "zh-CN", "light"),
            (375, "en-US", "light"),
            (430, "zh-HK", "dark"),
            (768, "fr-FR", "light"),
            (820, "en-US", "dark"),
            (1120, "zh-CN", "dark"),
            (1440, "en-US", "light"),
        ]:
            check_ui(
                browser, args.root, data, width, lang, scheme, offline=width == 375
            )
        check_static(browser, args.root, args.draft)
        if args.origin:
            downloads(browser, args.root, args.origin)
            camera_link(browser, args.origin, args.draft)
        browser.close()


if __name__ == "__main__":
    main()
