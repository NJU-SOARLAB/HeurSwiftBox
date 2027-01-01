"""Test CPU WebAssembly in a disposable desktop browser without network access.

Install onnxruntime-web@1.31.1 in a separate directory. Only the timing
harness uses that package. No ORT asset is published in the camera app.
"""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import cv2
from playwright.sync_api import sync_playwright
from suite import (
    ROOT,
    WORK,
    INTERNAL,
    MINI,
    VOC_TO_COCO,
    COCO_TO_VOC,
    detector_files,
    digest,
    factory,
    write_json,
)
from swiftbox_mini import MULTIPLE, RASTERS, WORKSPACE
from masks import mask_program
from reference import FILES, SEG_NETS
from latency import WARMUP, SEED, photos, timing, cpu_name

ORT = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
ORIGIN = "https://offline.invalid/"
MIME = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
}
OUT = WORK / "browser"
CANDIDATES = [*INTERNAL, *(name for name in FILES if name != "v2")]


def verify_sample(name, check):
    """Spot-check class and coordinates outside the timing loop.

    Browser and OpenCV resamplers can shift boxes or swap similar scores.
    The demo cyclist is a smoke test only, never an accuracy benchmark.
    """
    raster = cv2.imread(str(ROOT / "examples/cyclist.webp"))
    det, _, side = factory(name)()(raster)
    assert side >= 320 and len(check["boxes"]) >= 2
    if name in INTERNAL or name in SEG_NETS:
        assert check["foreground"] > 0
    matched = []
    used = set()
    for b in check["boxes"][:2]:
        x, y, X, Y = (b[k] for k in ("x0", "y0", "x1", "y1"))
        assert x < X and y < Y and 0 <= b["score"] <= 1
        options = []
        for rank, row in enumerate(det):
            if rank in used or row[4] != b["label"]:
                continue
            u, v, U, V = map(float, row[:4])
            area = max(0, min(U, X) - max(u, x)) * max(0, min(V, Y) - max(v, y))
            iou = area / ((X - x) * (Y - y) + (U - u) * (V - v) - area)
            options.append((iou, rank))
        if not options or max(options)[0] < 0.5:
            raise ValueError("CPU/browser decoder disagreement: " + name)
        overlap, rank = max(options)
        used.add(rank)
        matched.append(dict(iou=overlap, rank=rank + 1, score=float(det[rank, 5])))
    check["cpu_matches"] = matched


def config(name, items, count, rounds):
    program = detector_files(name)
    info = dict(
        files=[p.name for p in program],
        photos=[Path(x.path).name for x in items],
        mask=False,
        warmup=WARMUP,
        rounds=rounds,
    )
    if name in INTERNAL:
        info["mapping"] = COCO_TO_VOC.tolist()
        if name != "coco80":
            info["voc"] = VOC_TO_COCO.tolist()
        if name in MINI:
            w, h = RASTERS.get(name, (None, None))
            info["compact"] = dict(
                compact=True,
                fixed=w,
                height=h,
                slots=3 if name in MULTIPLE else 1,
                margins=name == "c100",
                packed=name == "pin",
                work=WORKSPACE.get(name, 0),
            )
        info["mask"] = mask_program(name).name
        program = [*program, mask_program(name)]
    else:
        recipe = "fastest" if name.startswith("fast") else name.rstrip("qw")
        info.update(
            recipe=recipe,
            size=dict(v1=320, fastest=352, v5=640, v11=320)[recipe],
            mask=name in SEG_NETS,
        )
    assert len(info["photos"]) == count + WARMUP
    return program, info


def run(browser, name, dist, items, count, rounds):
    program, info = config(name, items, count, rounds)
    sources = (
        [ROOT / "web/runtime.js", ROOT / "web/segment.js"]
        if name in INTERNAL
        else [dist / ORT[0]]
    )
    assets = {
        p.name: p for p in [*program, *sources, Path(__file__).with_name("browser.js")]
    }
    assets.update({Path(im.path).name: Path(im.path) for im in items})
    assets["sample.webp"] = ROOT / "examples/cyclist.webp"
    if name not in INTERNAL:
        assets.update({f: dist / f for f in ORT})
    html = (
        '<meta charset="utf-8">'
        + "".join(f'<script src="/{s.name}"></script>' for s in sources)
        + '<script src="/browser.js"></script>'
    )
    fetched = set()
    ctx = browser.new_context(service_workers="block")
    errors = []

    def intercept(route):
        req = route.request
        if req.url == ORIGIN:
            route.fulfill(body=html, content_type="text/html")
            return
        key = urlsplit(req.url).path[1:]
        if not req.url.startswith(ORIGIN) or key not in assets:
            errors.append(req.url)
            route.abort()
            return
        fetched.add(key)
        path = assets[key]
        route.fulfill(
            path=str(path),
            content_type=MIME.get(path.suffix, "application/octet-stream"),
        )

    ctx.route("**/*", intercept)
    page = ctx.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console",
        lambda event: print(event.text[:220]) if event.type == "error" else None,
    )
    page.goto(ORIGIN)
    try:
        result = page.evaluate("config => test(config)", info)
        if errors:
            raise RuntimeError(errors)
        for p in program:
            assert p.name in fetched
        if name not in INTERNAL:
            assert set(ORT).issubset(fetched), fetched
        verify_sample(name, result["check"])
        summary = {}
        for task, v in result["data"].items():
            assert len(v["ms"]) == count * rounds
            metrics = timing(v["ms"])
            heaps = v["heaps"]
            assert heaps and all(n > 0 and n % 65536 == 0 for n in heaps), (
                name,
                task,
                heaps,
            )
            if name in INTERNAL:
                assert len(heaps) == (2 if task == "mask" else 1), (name, task, heaps)
            summary[task] = dict(
                **metrics,
                total_boxes=v["nb"],
                mask_frames=v["nm"],
                samples_ms=v["ms"],
                linear_bytes=sum(heaps),
                linear_memories=heaps,
            )
            print(
                name,
                task,
                round(metrics["p50"], 2),
                round(metrics["p95"], 2),
                round(metrics["fps"], 2),
                v["nm"],
                "masks",
                heaps,
                "Wasm bytes",
                flush=True,
            )
        runtime = (
            {}
            if name in INTERNAL
            else {
                f: dict(
                    bytes=assets[f].stat().st_size,
                    gzip=len(gzip.compress(assets[f].read_bytes(), mtime=0)),
                    sha256=digest(assets[f]),
                )
                for f in ORT
            }
        )
        record = dict(
            model=name,
            hash=digest(*detector_files(name)),
            browser=browser.version,
            cpu=cpu_name(),
            cpuset=sorted(os.sched_getaffinity(0)),
            seed=SEED,
            photos=[im.name for im in items[WARMUP:]],
            count=count,
            rounds=rounds,
            warmup=WARMUP,
            ort=runtime,
            **summary,
            check=result["check"],
        )
        write_json(OUT / (name + ".json"), record)
    finally:
        ctx.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dist",
        type=Path,
        required=True,
        help="path to node_modules/onnxruntime-web/dist",
    )
    p.add_argument("--models", nargs="+", default=CANDIDATES, choices=CANDIDATES)
    p.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    assert (
        json.loads((args.dist.parent / "package.json").read_text())["version"]
        == "1.31.1"
    )
    os.sched_setaffinity(0, {args.cpu})
    sample = photos(WARMUP + args.count)
    executable = shutil.which("google-chrome") or shutil.which("chromium")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=executable,
            headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        try:
            for key in args.models:
                if args.resume and (OUT / (key + ".json")).exists():
                    continue
                run(browser, key, args.dist, sample, args.count, args.rounds)
        finally:
            browser.close()
