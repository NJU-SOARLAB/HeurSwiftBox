"""Time the real website kernel on raw, decoded photos under the V8 Wasm runtime."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import dataset


def run(args):
    if min(args.photos, args.loops) < 1 or args.warmup < 0:
        raise ValueError("Positive photos/loops and non-negative warmup required")
    w, h = map(int, args.resolution.split("x"))
    if min(w, h) < 320 or max(w, h) > 4096:
        raise ValueError("Expected 320 to 4096 pixels on both sides")
    images = dataset("dev")
    ids = np.random.default_rng(7201).choice(len(images), args.photos, replace=False)
    cv2.setNumThreads(1)
    with TemporaryDirectory() as temp:
        stack = Path(temp) / "frames.rgba"
        with stack.open("wb") as output:
            for i in ids:
                src = cv2.resize(
                    images[i].pixels(), (w, h), interpolation=cv2.INTER_LINEAR
                )
                output.write(cv2.cvtColor(src, cv2.COLOR_BGR2RGBA).tobytes())
        cfg = {
            "model": str(args.model.resolve()),
            "kernels": [str(x.resolve()) for x in [args.kernel, *args.compare]],
            "frames": str(stack),
            "width": w,
            "height": h,
            "photos": args.photos,
            "warmup": args.warmup,
            "loops": args.loops,
            "modes": args.mode,
        }
        out = subprocess.run(
            ["node", str(ROOT / "tools/bench_wasm.cjs")],
            input=json.dumps(cfg),
            text=True,
            capture_output=True,
        )
        if out.returncode:
            raise RuntimeError(out.stderr)
        report = json.loads(out.stdout)
    for item in report["rows"]:
        print(
            item["kernel"],
            item["mode"],
            "p50 %.2f ms, p95 %.2f ms" % (item["p50_ms"], item["p95_ms"]),
        )
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "models/swiftbox.sbx")
    p.add_argument("--kernel", type=Path, default=ROOT / "build/swiftbox.wasm")
    p.add_argument("--compare", nargs="*", type=Path, default=[])
    p.add_argument("--resolution", default="640x480")
    p.add_argument("--photos", type=int, default=48)
    p.add_argument("--loops", type=int, default=96)
    p.add_argument("--warmup", type=int, default=12)
    modes = ["fast", "balanced", "detail", "quality"]
    p.add_argument("--mode", nargs="+", choices=modes, default=modes)
    p.add_argument("--save", type=Path)
    run(p.parse_args())
