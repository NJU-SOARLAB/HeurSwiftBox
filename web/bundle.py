"""Pack the offline page and optionally a site with on-demand assets."""

import argparse
import re
import ast
import base64
import hashlib
import json
import runpy
import struct
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    20: "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视或显示器",
    80: (
        "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 "
        "鸟 猫 狗 马 羊 牛 象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 双板滑雪板 单板滑雪板 球 风筝 "
        "棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 餐刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 "
        "胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 "
        "烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷"
    ),
}
TITLES = {
    "swiftbox": "标准",
    "pocket": "Pocket",
    "nano": "Nano",
    "coco80": "扩展实验版",
}


def encode(data):
    return base64.b64encode(data).decode("ascii")


def core_archive():
    """Two files. No build scripts, web UI, generated executables or images."""
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name in ("portable/swiftbox.cpp", "models/swiftbox.sbx"):
            p = ROOT / name
            item = ZipInfo(p.name, date_time=(2027, 1, 1, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            z.writestr(
                item, p.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9
            )
    return stream.getvalue()


TINY = {
    "s10": "S10",
    "duo": "Duo",
    "c100": "C100",
    "pin": "Pin",
    "seed": "Seed",
    "c320": "C 568",
    "byte": "Byte",
    "grain": "Grain",
    "fold": "Fold",
    "trit": "Trit",
    "lite": "Lite",
    "sweep": "Sweep",
    "weave": "Weave",
}
FIXED = {
    "s10": 512,
    "duo": 512,
    "c100": 512,
    "pin": 512,
    "c320": 568,
    "seed": 576,
    "grain": 576,
    "fold": 576,
    "sweep": 576,
    "weave": 576,
}
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()


def metric(name):
    values = []
    for mode in ["fast", "balanced", "detail", "quality"]:
        if name in TINY:
            stats = json.loads((ROOT / "reports/mini/eval.json").read_text())["models"][
                name
            ]
            prefix = "VOC 2007 test · mAP@50 (11 pt)"
            score = stats["ranking"]["map07"]
        elif name == "coco80":
            stats = json.loads((ROOT / f"reports/coco/{mode}.json").read_text())
            prefix = f"COCO val2017 · AP50:95 {stats['metrics']['AP']:.2%} · AP50"
            score = stats["metrics"]["AP50"]
        else:
            stats = json.loads((ROOT / f"reports/voc/{name}-{mode}.json").read_text())
            prefix = "VOC 2007 test · mAP@50 (11 pt)"
            score = stats["ranking"]["map07"]
        point = stats.get("web_point", stats["operating_point"])
        cut = stats.get("web_threshold", stats.get("threshold", 0.28))
        values.append(
            f"{prefix} {score:.2%} · P {point['precision']:.1%} / R {point['recall']:.1%} @ {cut:.2f}"
        )
    return values


def attach_curve(info, record):
    """Pack observed validation-independent counts into tenths of a percent."""
    total = sum(record["ranking"]["totals"])
    counts = record["threshold_counts"]
    assert [q[0] for q in counts] == list(range(5, 91))
    info["curve"] = [
        v
        for _, tp, fp in counts
        for v in (round(1000 * tp / max(1, tp + fp)), round(1000 * tp / total))
    ]


def reference_ap(key):
    """Compare only like-for-like 20-class scores. Use the same native protocol."""
    if key in TINY:
        result = json.loads((ROOT / "reports/mini/eval.json").read_text())["models"][
            key
        ]
    else:
        result = json.loads((ROOT / f"reports/voc/{key}-quality.json").read_text())
    assert result["images"] == 4952
    return round(100 * result["ranking"]["map07"], 4)


def scores_for_masks(models, mask):
    """Only show automatic AP when both Wasm modules match the measurement."""
    root = ROOT / "reports"

    def load(name):
        return json.loads((root / name).read_text())

    digest = hashlib.sha256(mask).hexdigest()
    prompt = [load(f"masks/voc07-test-{k}.json") for k in ("generic", "prompt")]
    assert all(i["mask_sha256"] == digest and i["instances"] == 607 for i in prompt)
    for key, tag in (
        ("swiftbox", "auto"),
        ("s10", "s10"),
        ("duo", "duo"),
        ("weave", "weave"),
    ):
        if key not in models:
            continue
        compact = key in TINY
        detector = (
            load("mini/eval.json")["models"][key]
            if compact
            else load("web/swiftbox-quality.json")
        )
        voc = load(f"masks/voc07-test-{tag}.json")
        coco = load(f"masks/coco-val-{tag}.json")
        boxes = load(f"coco/web-shared-{key}.json")
        actual = detector["combined_sha256"]["duomask.wasm"] if key == "duo" else digest
        assert voc["mask_sha256"] == coco["mask_sha256"] == actual
        assert voc["prediction_sha256"] == detector["prediction_sha256"]
        assert voc["images"] == 210 and coco["images"] == boxes["images"] == 5000
        engine = (
            (ROOT / f"mini/release/{key}.wasm").read_bytes()
            if compact
            else (ROOT / "models/swiftbox.sbx").read_bytes()
            + (ROOT / "build/swiftbox.wasm").read_bytes()
        )
        check = hashlib.sha256(engine).hexdigest()
        measured = detector["wasm_sha256" if compact else "build_hash"]
        if key == "duo":
            assert detector["verified_combined_wasm"] and check == measured
            measured = actual
            check = hashlib.sha256(
                (ROOT / "mask/release/duomask.wasm").read_bytes()
            ).hexdigest()
        if (
            check != measured
            or check != boxes["build_hash"]
            or check != coco["build_hash"]
        ):
            continue
        models[key]["maskAP"] = [
            f"{voc['mask']['map07']:.2%}",
            f"{coco['mask']['metrics']['AP50']:.2%}",
        ]
        if compact:
            m = boxes["metrics"]
            models[key]["webShared"] = f"AP50 {m['AP50']:.2%} · AP50:95 {m['AP']:.2%}"
    return [f"{row['mean_iou']:.2%}" for row in prompt]


def add_benchmark_summaries(models, mask_wasm):
    """Reuse only a few verified figures. Never bundle the full report with the camera."""
    path = ROOT / "reports/benchmarks/results.json"
    if not path.is_file():
        return
    report = json.loads(path.read_bytes())
    if report["partial"]:
        return
    shared_mask = (
        hashlib.sha256(mask_wasm).hexdigest() == report["mask_program"]["sha256"]
    )
    selected = {
        (row["model"], row["task"], row["split"]): row
        for row in report["rows"]
        if row["view"] == "common" and row["split"] in ("voc07", "coco", "ade")
    }
    for name, model in models.items():
        key = "max" if name == "swiftbox" else name
        if key not in report["models"]:
            continue
        if name == "duo":
            compiled = (ROOT / "mask/release/duomask.wasm").read_bytes()
        elif model.get("compact"):
            compiled = (ROOT / f"mini/release/{name}.wasm").read_bytes()
        else:
            tag = "swiftbox80" if name == "coco80" else "swiftbox"
            compiled = (ROOT / f"models/{name}.sbx").read_bytes() + (
                ROOT / f"build/{tag}.wasm"
            ).read_bytes()
        sha = hashlib.sha256(compiled).hexdigest()
        if report["models"][key]["hash"] != sha:
            continue
        model["comparison"] = key

        def metrics(task, split):
            row = selected[key, task, split]
            assert row["program"] == sha and row["scope"] == 20
            return row["metrics"]

        results = metrics("box", "coco")
        model["webShared"] = f"AP50 {results['AP50']:.2%} · AP50:95 {results['AP']:.2%}"
        if name in ("nano", "pocket"):
            score = metrics("box", "voc07")["AP50"]
            model["web"] = f"VOC 2007 test · mAP@50 (11 pt) {score:.2%}"
        if shared_mask or key == "duo":
            model["maskAP"] = [
                f"{metrics('mask', split)['AP50']:.2%}" for split in ("voc07", "coco")
            ]
    # The home chart never downloads the full benchmark or any neural weights.
    # Keep published precision so close points have the same frontier on both pages.
    overview = {}
    for key, record in report["models"].items():
        item = {"name": record["name"], "family": record["family"]}
        for task in ("box", "mask"):
            if (key, task, "voc07") not in selected:
                continue
            cpu = report["timing"]["cpu"][key][task]
            web = report["timing"]["browser"].get(key, {}).get(task, {})
            voc = selected[key, task, "voc07"]["metrics"]
            item[task] = {
                "size": record["box" if task == "box" else "mask_cost"]["bytes"],
                "cpu": cpu["p50"],
                "web": web.get("p50"),
                "voc07": voc["AP50"],
                "coco": selected[key, task, "coco"]["metrics"]["AP"],
            }
            if task == "mask":
                item[task]["ade"] = selected[key, task, "ade"]["metrics"]["mIoU"]
        overview[key] = item
    return overview


def build(path, variants, site=False):
    if site:
        path.mkdir(parents=True, exist_ok=True)
        path = path / "index.html"

    def put(file, data):
        if not site:
            return encode(data)
        (path.parent / file).write_bytes(data)
        return "./" + file + "?v=" + hashlib.sha256(data).hexdigest()[:12]

    models, kernels = {}, {}
    for name in variants:
        data = (ROOT / f"models/{name}.sbx").read_bytes()
        code = struct.unpack_from("<I", data, 12)[0]
        n = {1: 20, 80: 80}[code]
        if n not in kernels:
            tag = "swiftbox80" if n == 80 else "swiftbox"
            labels = CATEGORIES[n].split()
            assert len(labels) == n
            code_path = ROOT / "portable" / (tag + ".cpp")
            kernels[n] = dict(
                code=put(code_path.name, code_path.read_bytes()),
                cppbytes=code_path.stat().st_size,
                wbytes=(ROOT / f"build/{tag}.wasm").stat().st_size,
                wasm=put(tag + ".wasm", (ROOT / f"build/{tag}.wasm").read_bytes()),
                labels=labels,
            )
            if site:
                short = tag + "-scalar.wasm"
                kernels[n]["scalar"] = put(short, (ROOT / "build" / short).read_bytes())
        models[name] = dict(
            filename="swiftbox80.cpp" if n == 80 else "swiftbox.cpp",
            title=TITLES[name],
            en={"coco80": "Experimental", "swiftbox": "Standard"}.get(
                name, TITLES[name]
            ),
            count=n,
            source=kernels[n]["cppbytes"] + len(data),
            pbytes=len(data),
            kib=f"{len(data) / 1024:.1f}",
            params=put(name + ".sbx", data),
            metric=metric(name),
        )
        if name not in ("swiftbox", "coco80"):
            continue
        kernel = "swiftbox80" if n == 80 else "swiftbox"
        engine_hash = hashlib.sha256(
            data + (ROOT / f"build/{kernel}.wasm").read_bytes()
        ).hexdigest()
        for key, report_name in [
            ("shared", f"shared-{name}.json"),
            ("webShared", f"web-shared-{name}.json"),
            ("web", f"web-{name}.json"),
        ]:
            src = ROOT / "reports/coco" / report_name
            if not src.exists() or (name == "swiftbox" and key == "web"):
                continue
            record = json.loads(src.read_text())
            if key == "shared":
                if record.get("model_sha256") != hashlib.sha256(data).hexdigest():
                    continue
            elif record.get("build_hash") != engine_hash:
                continue
            assert record["preset"] == "quality" and record["images"] == 5000
            assert len(record["per_class_ap50"]) == (80 if key == "web" else 20)
            ap = record["metrics"]
            summary = f"AP50 {ap['AP50']:.2%} · AP50:95 {ap['AP']:.2%}"
            if key == "web":
                pt = record["operating_point"]
                summary = f"COCO val2017 · {summary} · P {pt['precision']:.1%} / R {pt['recall']:.1%} @ {pt['threshold']:.2f}"
            models[name][key] = summary
    if "coco80" in variants and 20 in kernels:
        measured_mini = json.loads((ROOT / "reports/mini/eval.json").read_text())[
            "models"
        ]
        for key, title in TINY.items():
            release = ROOT / "mini/release"
            stem = key
            if key == "duo":
                # The demo uses one module containing both functions. Keep
                # the smaller box-only files available as direct downloads.
                if site:
                    for filename in ("duo.c", "duo.wasm", "duo-scalar.wasm"):
                        put(filename, (release / filename).read_bytes())
                release, stem = ROOT / "mask/release", "duomask"
            c = (release / (stem + ".c")).read_bytes()
            wasm = (release / (stem + ".wasm")).read_bytes()
            table = re.findall(rb'"(?:\\.|[^"\\])*"', c)
            assert len(table) == (2 if key == "duo" else 1), key
            params = sum(len(ast.literal_eval("b" + s.decode("ascii"))) for s in table)
            models[key] = dict(
                filename=stem + ".c",
                title=title,
                en=title,
                count=20,
                compact=True,
                cut=measured_mini[key]["web_threshold"],
                fixed=FIXED.get(key),
                height={"pin": 512, "s10": 384, "duo": 384}.get(key, 320),
                slots=3 if key in ("sweep", "weave", "s10", "duo") else 1,
                pbytes=params,
                cbytes=len(c),
                wbytes=len(wasm),
                wasm=put(stem + ".wasm", wasm),
                code=put(stem + ".c", c),
                metric=metric(key),
            )
            standalone = wasm
            if key in ("s10", "duo"):
                attach_curve(models[key], measured_mini[key])
                models[key]["work"] = 4 * 1024 * 1024
                filename = stem + "-scalar.wasm"
                standalone = (release / filename).read_bytes()
                models[key]["scalar"] = put(filename, standalone)
                if key == "duo":
                    models[key]["bundled"] = True
            if key == "c100":
                check = json.loads(
                    (ROOT / "reports/mini/c100-shuffle.json").read_text()
                )
                assert hashlib.sha256(c).hexdigest() == check["source_sha256"]
                assert len(c) == 100 and check["images"] == 4952
                models[key].update(
                    measured=f"{check['map07']['actual']:.2%}",
                    shuffled=f"{check['map07']['shuffled_mean']:.2%}",
                    repeats=check["draws"],
                )
            if key in ("pin", "seed"):
                assembly = (ROOT / "mini" / key / "detector.S").read_bytes()
                reports = json.loads((ROOT / "reports/mini/eval.json").read_text())[
                    "models"
                ][key]
                binary = (ROOT / f"build/mini/{key}-x64.bin").read_bytes()
                assert reports["verified_x64"] and reports["size_x64"] == len(binary)
                models[key].update(
                    asm=put(key + ".S", assembly),
                    abytes=len(assembly),
                    native=put(key + "-x64.bin", binary),
                    x64=len(binary),
                )
            if key in ("c100", "pin", "seed", "weave", "s10", "duo"):
                raw = (ROOT / "tiny" / f"{key}.html").read_bytes()
                assert encode(standalone).encode() in raw, f"Rebuild {key}.html"
                models[key].update(tiny=put(key + ".html", raw), pageSize=len(raw))
        kernels[20]["names"] = VOC
    for key, info in models.items():
        if info["count"] == 20:
            info["ap"] = reference_ap(key)
    if "swiftbox" in models:
        if site:
            archive = core_archive()
            models["swiftbox"].update(
                archive=put("SwiftBox-Core.zip", archive), archiveBytes=len(archive)
            )
        measured = ROOT / "reports/web/swiftbox-quality.json"
        if measured.exists():
            stat = json.loads(measured.read_text())
            tag = hashlib.sha256(
                (ROOT / "models/swiftbox.sbx").read_bytes()
                + (ROOT / "build/swiftbox.wasm").read_bytes()
            ).hexdigest()
            if stat["build_hash"] == tag and stat["images"] == 4952:
                pt = stat["operating_point"]
                models["swiftbox"]["web"] = (
                    f"VOC 2007 test · mAP@50 (11 pt) {stat['ranking']['map07']:.2%} · P {pt['precision']:.1%} / R {pt['recall']:.1%} @ {stat['threshold']:.2f}"
                )
                if "threshold_counts" in stat:
                    attach_curve(models["swiftbox"], stat)
    sample = put("cyclist.webp", (ROOT / "examples/cyclist.webp").read_bytes())
    if not site:
        sample = "data:image/webp;base64," + sample
    mask_root = ROOT / "mask/release"
    mask_c = (mask_root / "swiftmask.c").read_bytes()
    mask_wasm = (mask_root / "swiftmask.wasm").read_bytes()
    mask_data = dict(
        code=put("swiftmask.c", mask_c),
        wasm=put("swiftmask.wasm", mask_wasm),
        cbytes=len(mask_c),
        wbytes=len(mask_wasm),
        promptIoU=scores_for_masks(models, mask_wasm),
        voc=VOC,
    )
    overview = add_benchmark_summaries(models, mask_wasm)
    reader = runpy.run_path(str(ROOT / "web/source_view.py"))["build"](
        models, camera=True
    )
    cfg = dict(
        remote=site,
        kernels=kernels,
        variants=models,
        sample=sample,
        maskProgram=mask_data,
        overview=overview,
    )
    if site:
        # Keep optional photos out of the single-file offline demo.
        folder = ROOT / "examples/gallery"
        photos = json.loads((folder / "photos.json").read_text())
        assert photos[0]["id"] == "cyclist"
        assert len({p["id"] for p in photos}) == len(photos) == 16  # 4 × 4 sprite
        (path.parent / "samples").mkdir(exist_ok=True)
        for photo in photos:
            key = photo["id"]
            assert re.fullmatch(r"[a-z0-9-]+", key)
            photo["url"] = sample if key == "cyclist" else put(
                f"samples/{key}.webp", (folder / f"{key}.webp").read_bytes()
            )
        cfg["photos"] = photos
        cfg["thumbnails"] = put("samples/thumbs.webp", (folder / "thumbs.webp").read_bytes())
    config = "\n".join(
        f"const {key} = {json.dumps(val, ensure_ascii=False)};"
        for key, val in cfg.items()
    )

    def web(file):
        return (ROOT / "web" / file).read_text(encoding="utf-8")

    js = "\n".join(
        [
            "'use strict';",
            config,
            web("runtime.js"),
            web("client.js"),
            web("segment.js"),
            web("pareto.js"),
            web("overview.js"),
            web("gallery.js") if site else "",
            web("app.js"),
        ]
    )
    css = web("theme.css") + "\n" + web("pareto.css")
    template = web("template.html")
    csp = "default-src 'none'; worker-src blob:; media-src blob:; base-uri 'none'; form-action 'none'; object-src 'none';"
    if site:
        css += "\n" + web("gallery.css")
        reader_path = put("source.js", reader.encode())
        js += "\n" + web("load_source.js").replace("__READER_URL__", reader_path)
        csp += " script-src 'self' 'wasm-unsafe-eval'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'"
        style = put("theme.css", css.encode())
        program = put("app.js", js.encode())
        head = f'<link rel="stylesheet" href="{style}"><link rel="canonical" href="https://www.soar-lab.org/swiftbox/">'
        body = f'<script src="{program}" defer></script>'
    else:
        csp += " script-src 'unsafe-inline' 'wasm-unsafe-eval'; img-src data: blob:; style-src 'unsafe-inline'"
        js += "\n" + reader
        assert "</script" not in js
        head = "<style>" + css + "</style>"
        body = "<script>" + js + "</script>"
    template = (
        template.replace("__HEAD__", head)
        .replace("__CSP__", csp)
        .replace("__BODY__", body)
    )
    path.write_text(template, encoding="utf-8")
    print(path, len(template.encode()), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "SwiftBox.html")
    parser.add_argument("--only", choices=TITLES, help="embed just one model")
    parser.add_argument(
        "--site", type=Path, help="also write a lazy-loading website to DIRECTORY"
    )
    parser.add_argument(
        "--extra", action="store_true", help="enable the experimental 80-class model"
    )
    args = parser.parse_args()
    variants = ["swiftbox", "pocket", "nano"] + (["coco80"] if args.extra else [])
    variants = [args.only] if args.only else variants
    build(args.output, variants)
    if args.site:
        build(args.site, variants, True)
        # Keep the report and its downloads outside the camera's request path.
        # Use a sibling module explicitly to work with Python's isolated mode.
        runpy.run_path(str(ROOT / "web/benchmarks.py"))["build"](site=args.site)
