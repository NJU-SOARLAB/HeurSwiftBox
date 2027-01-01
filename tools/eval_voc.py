"""Evaluate the shipped C API itself. Never fit or change the model here."""

import argparse
import ctypes as C
import hashlib
import json
import os
import sys
import threading
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "training")]
from data import dataset, evaluate
from swiftbox import Detector

cv2.setNumThreads(1)


def detect(images, cfg):
    if getattr(cfg, "cache", None) is not None:
        return checkpointed(images, cfg)
    return infer(images, cfg)


def checkpointed(images, cfg):
    """Resume long evaluations in 500-photo chunks, with atomic cache writes."""
    with Detector(cfg.model, cfg.preset, 0.0, library=cfg.lib) as detector:
        library = Path(detector._lib._name)
        backend = detector.backend
    model = Path(cfg.model or ROOT / "models/swiftbox.sbx")
    identity = hashlib.sha256(model.read_bytes() + library.read_bytes())
    opts = [cfg.preset, cfg.size, cfg.candidates, cfg.density, cfg.nms, cfg.profile]
    identity.update(json.dumps([backend, cv2.__version__, opts, 1]).encode())
    cfg.cache.mkdir(parents=True, exist_ok=True)
    predictions, timings = [], []
    for start in range(0, len(images), 500):
        subset = images[start : start + 500]
        tag = identity.copy()
        for photo in subset:
            # COCO files are stored in an archive with a verified entry CRC.
            if hasattr(photo, "crc"):
                key = [photo.name, photo.width, photo.height, photo.crc, photo.length]
                tag.update(json.dumps(key).encode())
            else:
                tag.update(hashlib.sha256(Path(photo.path).read_bytes()).digest())
        path = cfg.cache / (tag.hexdigest() + ".npz")
        reused = path.is_file()
        if reused:
            with np.load(path, allow_pickle=False) as z:
                sizes = z["counts"]
                assert len(sizes) == len(subset) and sum(sizes) == len(z["boxes"])
                rows = np.split(z["boxes"], np.cumsum(sizes)[:-1])
                elapsed = z["ms"]
        else:
            rows, elapsed = infer(subset, cfg)
            with tempfile.NamedTemporaryFile(dir=cfg.cache, delete=False) as f:
                np.savez(
                    f,
                    boxes=np.concatenate(rows),
                    counts=list(map(len, rows)),
                    ms=elapsed,
                )
            os.replace(f.name, path)
        predictions.extend(rows)
        timings.append(elapsed)
        print(
            cfg.preset, len(predictions), "cached" if reused else "measured", flush=True
        )
    return predictions, np.concatenate(timings)


def infer(images, cfg):
    local = threading.local()

    def one(im):
        if not hasattr(local, "net"):
            net = local.net = Detector(cfg.model, cfg.preset, 0.0, library=cfg.lib)
            for key in ("size", "candidates", "density", "nms"):
                v = getattr(cfg, key)
                if v is not None:
                    setattr(net.options, key, v)
            if cfg.profile:
                net._lib.sb_timing.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
                net._lib.sb_timing.restype = None
        img = im.pixels()
        t0 = time.perf_counter_ns()
        ans = local.net.detect(img)
        dt = (time.perf_counter_ns() - t0) * 1.0e-6
        rasters = local.net.rasters
        if len(rasters) != local.net.options.passes or any(
            min(pair) < 320 for pair in rasters
        ):
            raise RuntimeError(f"unexpected detector size {rasters}")
        out = np.asarray(
            [[d.x0, d.y0, d.x1, d.y1, d.label, d.score] for d in ans], np.float32
        ).reshape(-1, 6)
        times = [dt]
        if cfg.profile:
            ts = (C.c_double * 7)()
            local.net._lib.sb_timing(local.net._handle, ts)
            times += [x * 0.001 for x in ts]
        return out, times

    with ThreadPoolExecutor(cfg.jobs) as pool:
        rows = list(pool.map(one, images))
    preds, times = zip(*rows)
    return list(preds), np.asarray(times)


def run(cfg):
    images = dataset(cfg.split)
    if cfg.limit:
        images = images[: cfg.limit]
    t = time.monotonic()
    preds, times = detect(images, cfg)
    print(
        "images",
        len(images),
        cfg.preset,
        "elapsed",
        round(time.monotonic() - t, 2),
        "recorded median (ms)",
        np.round(np.median(times, 0), 4),
    )
    metrics = evaluate(images, preds, verbose=not cfg.short)
    print(f"AP07={metrics['map07'] * 100:.3f} AP={metrics['map'] * 100:.3f}")
    point = evaluate(images, preds, min_score=cfg.threshold, verbose=False)
    print(
        f"threshold={cfg.threshold} P={point['precision'] * 100:.2f} R={point['recall'] * 100:.2f}"
    )
    if cfg.save:
        native = [j for j, im in enumerate(images) if min(im.width, im.height) >= 320]
        source = [images[j] for j in native]
        found = [preds[j] for j in native]
        result = dict(
            model=Path(cfg.model or "swiftbox.sbx").name,
            min_processed_side=320,
            native_320=dict(
                images=len(native),
                ranking=evaluate(source, found, verbose=False),
                operating_point=evaluate(
                    source, found, min_score=cfg.threshold, verbose=False
                ),
            ),
            split=cfg.split,
            images=len(images),
            preset=cfg.preset,
            threshold=cfg.threshold,
            ranking=metrics,
            ranking_iou75=evaluate(images, preds, overlap=0.75, verbose=False),
            operating_point=point,
        )
        if result["model"] == "swiftbox.sbx":
            result["web_threshold"] = 0.40
            result["web_point"] = evaluate(images, preds, min_score=0.40, verbose=False)
        Path(cfg.save + ".json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(
            cfg.save + ".npz",
            detections=np.concatenate(preds),
            counts=list(map(len, preds)),
            times=times,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--model")
    p.add_argument("--lib")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument(
        "--cache", type=Path, help="Optional folder for completed 500-image blocks"
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--size", type=int)
    p.add_argument("--density", type=int)
    p.add_argument("--candidates", type=int)
    p.add_argument("--nms", type=float)
    p.add_argument("--preset", default="balanced")
    p.add_argument("--threshold", type=float, default=0.28)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--short", action="store_true")
    p.add_argument("--save")
    run(p.parse_args())
