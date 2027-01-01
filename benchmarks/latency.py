"""End-to-end CPU timer. One pinned logical CPU, one process per method and task."""

import argparse
import gc
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from suite import INTERNAL, WORK, detector_files, digest, factory, images, write_json
from reference import FILES, SEG_NETS
from masks import mask_program, swift_masks
from swiftmask import Segmenter

OUT = WORK / "latency"
WARMUP = 8
COUNT = 128
SEED = 93026


def photos(n):
    src = images("voc07")
    rng = np.random.default_rng(SEED)
    take = rng.permutation(len(src))[:n]
    return [src[i] for i in take]


def timing(ms):
    arr = np.array(ms, float)
    assert np.isfinite(arr).all() and np.all(arr > 0)
    return dict(
        p50=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        mean=float(np.mean(arr)),
        fps=float(1000 / arr.mean()),
    )


def cpu_name():
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor()


def run(name, task, count, rounds):
    inputs = photos(WARMUP + count)
    frames = [im.pixels() for im in inputs]
    proc = psutil.Process()
    gc.collect()
    mem = proc.memory_info().rss
    start = time.perf_counter()
    predict = factory(name)()
    segment = task == "mask"
    engine = (
        Segmenter(mask_program(name), wasm=True)
        if segment and name in INTERNAL
        else None
    )
    init_ms = (time.perf_counter() - start) * 1000
    loaded = proc.memory_info().rss

    def one(bgr):
        t = time.perf_counter_ns()
        boxes, masks, side = predict(bgr)
        use_mask = bool(segment and len(boxes))
        if use_mask:
            if engine:
                masks = swift_masks(engine, bgr, boxes)
            result = masks(0)
        elapsed = (time.perf_counter_ns() - t) * 1e-6
        assert side >= 320 and np.isfinite(boxes).all()
        if use_mask:
            assert result.width == bgr.shape[1] and result.height == bgr.shape[0]
        return elapsed, len(boxes), int(use_mask)

    warm = [one(im)[0] for im in frames[:WARMUP]]
    gc.collect()
    times = []
    cpu0 = time.process_time()
    t = time.perf_counter()
    for _ in range(rounds):
        times.extend(one(frame) for frame in frames[WARMUP:])
    seconds = time.perf_counter() - t
    ratio = (time.process_time() - cpu0) / seconds
    steady = proc.memory_info().rss
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1024 if sys.platform.startswith("linux") else 1
    )
    elapsed, nboxes, nmasks = zip(*times)
    stats = timing(elapsed)
    report = dict(
        model=name,
        task=task,
        hash=digest(*detector_files(name)),
        cpu=cpu_name(),
        cpuset=sorted(os.sched_getaffinity(0)),
        photos=[im.name for im in inputs[WARMUP:]],
        seed=SEED,
        count=count,
        rounds=rounds,
        warmup=warm,
        init_ms=init_ms,
        **stats,
        thread_utilization=ratio,
        baseline_rss=mem,
        loaded_rss=loaded,
        steady_rss=steady,
        peak_rss=peak,
        peak_increase=max(0, peak - mem),
        total_boxes=sum(nboxes),
        mask_frames=sum(nmasks),
        samples_ms=list(elapsed),
    )
    write_json(OUT / f"{name}-{task}.json", report)
    print(
        name,
        task,
        round(stats["p50"], 2),
        round(stats["p95"], 2),
        round(stats["fps"], 2),
        "cpu fraction",
        round(ratio, 3),
        "rss delta",
        round(report["peak_increase"] / 2**20, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=[*INTERNAL, *FILES])
    p.add_argument(
        "--tasks", nargs="+", choices=("box", "mask"), default=["box", "mask"]
    )
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--child", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = p.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    for name in args.models:
        for task in args.tasks:
            if task == "mask" and name not in INTERNAL and name not in SEG_NETS:
                continue
            if args.child:
                run(name, task, args.count, args.rounds)
            else:
                if args.resume and (OUT / f"{name}-{task}.json").exists():
                    continue
                env = dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                )
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--child",
                        "--models",
                        name,
                        "--tasks",
                        task,
                        "--count",
                        str(args.count),
                        "--rounds",
                        str(args.rounds),
                    ],
                    check=True,
                    env=env,
                )
