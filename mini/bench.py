"""Time the exact C and optional x86-64 functions on a rotating set of raw frames."""

from pathlib import Path
import hashlib
import argparse, json, platform
from time import perf_counter_ns
import cv2, numpy as np
from test_c import detector, dataset, RELEASE, FIXED, height, WORKSPACE, MULTIPLE


def main(cfg):
    images = dataset("dev")
    ids = np.random.default_rng(7201).choice(len(images), cfg.photos, replace=False)
    rgb = [images[i].pixels() for i in ids]
    rows = []
    names = [p.stem for p in RELEASE.glob("*.c")]
    if cfg.assembly:
        names.append("seed-x64")
        if "bmi2" in Path("/proc/cpuinfo").read_text().split():
            names.append("pin-x64")
    for width, h in [(576, 320), (568, 320), (512, 512), (512, 320), (512, 384)]:
        frames = [
            cv2.cvtColor(
                cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGBA,
            )
            for im in rgb
        ]
        for name in sorted(names):
            if (FIXED.get(name, 576), height(name)) != (width, h):
                continue
            f = detector(name)
            count = 60 if name in MULTIPLE else 20
            output = np.zeros((count, 5), np.float32)
            if name in ("pin", "pin-x64"):
                output = np.zeros((count, 2), np.uint32)
            elif name == "c100":
                output = np.zeros(count, np.uint32)
            scratch = np.empty(WORKSPACE[name], "B") if name in WORKSPACE else None
            args = [
                (
                    a.ctypes.data,
                    *(() if name in FIXED else (width, 320)),
                    output.ctypes.data,
                    *(() if scratch is None else (scratch.ctypes.data,)),
                )
                for a in frames
            ]
            if name in ("pin", "pin-x64", "c100"):
                args = [arg[::-1] for arg in args]
            times = []
            for i in range(-cfg.warmup, cfg.loops):
                inputs = args[i % len(args)]
                start = perf_counter_ns()
                if name == "c100":
                    output.fill(0)
                f(*inputs)
                ns = perf_counter_ns() - start
                if i >= 0:
                    times.append(ns * 1.0e-6)
            assert np.isfinite(output).all()
            row = dict(
                name=name,
                source_sha256=hashlib.sha256(
                    (
                        (
                            Path(__file__).resolve().parents[1]
                            / "build/mini"
                            / f"{name}.bin"
                        )
                        if name.endswith("-x64")
                        else RELEASE / f"{name}.c"
                    ).read_bytes()
                ).hexdigest(),
                width=width,
                height=height(name),
                output_records=count,
                mean_ms=float(np.mean(times)),
                p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                p99_ms=float(np.percentile(times, 99)),
            )
            print(
                name,
                width,
                "mean %.3f ms, median %.3f ms, p95 %.3f ms"
                % (row["mean_ms"], row["p50_ms"], row["p95_ms"]),
                flush=True,
            )
            rows.append(row)
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next(
            (
                r.split(":", 1)[1].strip()
                for r in cpuinfo.read_text().splitlines()
                if r.startswith("model name")
            ),
            cpu,
        )
    result = dict(
        cpu=cpu,
        os=platform.system(),
        arch=platform.machine(),
        threads=1,
        photos=cfg.photos,
        loops=cfg.loops,
        warmup=cfg.warmup,
        collection="VOC 2007 val",
        method="One ctypes call. Input is a decoded, pre-sized RGBA frame. Includes all operations inside d() and clearing C100's output array. Excludes decode, external resize, display, thresholding, and output buffer allocation.",
        rows=rows,
    )
    if cfg.save:
        cfg.save.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", type=int, default=128)
    p.add_argument("--loops", type=int, default=512)
    p.add_argument("--warmup", type=int, default=32)
    p.add_argument("--assembly", action="store_true")
    p.add_argument("--save", type=Path)
    cfg = p.parse_args()
    if not 1 <= cfg.photos <= 2510 or cfg.loops < 1 or cfg.warmup < 0:
        p.error("invalid frame count")
    main(cfg)
