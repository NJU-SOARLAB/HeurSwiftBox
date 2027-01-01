"""Single-stream latency of the C API on a rotating set of decoded photos."""

import argparse
import ctypes as C
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "training")]
from swiftbox import Detector

cv2.setNumThreads(1)


def inputs(cfg):
    if cfg.images:
        frames = []
        for path in cfg.images:
            a = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if a is None:
                raise ValueError(path)
            frames.append(a)
        return frames
    from data import dataset

    images = dataset(cfg.split)
    take = np.random.default_rng(7201).choice(
        len(images), min(len(images), cfg.photos), replace=False
    )
    return [images[i].pixels() for i in take]


def time_calls(net, frames, loops, warmup):
    fn = net._lib.sb_detect
    handle = net._handle
    opts = C.byref(net.options)
    raw = [
        (
            handle,
            im.ctypes.data,
            im.shape[1],
            im.shape[0],
            im.strides[0],
            0,
            opts,
            net._buf,
            len(net._buf),
        )
        for im in frames
    ]
    ms = []
    boxes = 0
    for j in range(-warmup, loops):
        args = raw[j % len(raw)]
        t = perf_counter_ns()
        n = fn(*args)
        dt = perf_counter_ns() - t
        if n < 0:
            raise RuntimeError(n)
        if j >= 0:
            boxes += n
            ms.append(dt * 1e-6)
    mean = float(np.mean(ms))
    return dict(
        frames=loops,
        boxes=boxes,
        mean_ms=mean,
        p50_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        p99_ms=float(np.percentile(ms, 99)),
        fps=1000 / mean,
    )


def run(cfg):
    source = inputs(cfg)
    data = []
    for resolution in cfg.resolution:
        if resolution == "original":
            frames = source
        else:
            w, h = map(int, resolution.split("x"))
            frames = [
                np.ascontiguousarray(
                    cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
                )
                for im in source
            ]
        for model in cfg.model:
            for mode in cfg.mode:
                with Detector(model, mode, library=cfg.library) as net:
                    meta = dict(
                        model=model.name,
                        backend=net.backend,
                        bytes=model.stat().st_size,
                        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                        mode=mode,
                        images=len(frames),
                        resolution=resolution,
                        grid_scale=net.options.size,
                        candidates=net.options.candidates,
                        passes=net.options.passes,
                        threshold=round(net.options.threshold, 3),
                        warmup=cfg.warmup,
                    )
                    result = {**meta, **time_calls(net, frames, cfg.loops, cfg.warmup)}
                    result["last_rasters"] = net.rasters
                    assert (
                        len(net.rasters) == net.options.passes
                        and min(map(min, net.rasters)) >= 320
                    )
                    data.append(result)
                    print(
                        "{model:16s} {mode:9s} {resolution:10} mean={mean_ms:.3f} ms p50={p50_ms:.3f} ms "
                        "p95={p95_ms:.3f} ms {fps:.1f} FPS".format(**result),
                        flush=True,
                    )
    if cfg.save:
        cpu = platform.processor()
        if Path("/proc/cpuinfo").exists():
            cpu = next(
                (
                    s.split(":", 1)[1].strip()
                    for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")
                ),
                cpu,
            )
        report = dict(
            cpu=cpu,
            os=platform.system(),
            arch=platform.machine(),
            threads=1,
            method="Batch 1, decoded BGR input to C API boxes. Includes internal resize, feature extraction, scoring, box fusion, and ctypes call. Excludes decoding, external resize, rendering and file I/O.",
            collection="custom files" if cfg.images else cfg.split,
            rows=data,
        )
        cfg.save.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "images",
        type=Path,
        nargs="*",
        help="One or more input paths, otherwise sample a dataset",
    )
    p.add_argument(
        "--model", type=Path, nargs="+", default=[ROOT / "models/swiftbox.sbx"]
    )
    p.add_argument("--library", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument(
        "--mode", nargs="+", default=["fast", "balanced", "detail", "quality"]
    )
    p.add_argument("--photos", type=int, default=128)
    p.add_argument("--resolution", nargs="+", default=["original"])
    p.add_argument("--loops", type=int, default=512)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--save", type=Path)
    cfg = p.parse_args()
    if cfg.photos < 1 or cfg.loops < 1 or cfg.warmup < 0:
        p.error("Invalid sample count")
    run(cfg)
