#!/usr/bin/env python3
"""Write one mask and transparent PNG per SwiftBox detection or manual box."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
from swiftbox import Detector
from swiftbox_mini import MiniDetector, default_threshold
from swiftmask import Segmenter, GENERIC
from detect import COLORS


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def run(args):
    if args.output.exists() and (
        not args.output.is_dir() or any(args.output.iterdir())
    ):
        raise ValueError("choose a new or empty output directory")
    im = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"unable to read {args.image}")
    if args.compact == "duo":
        # Use both entry points from one shared object by default. The
        # explicit Wasm switch selects the same mask function in duomask.wasm.
        args.library = args.library or ROOT / "build/mini/duomask.so"
        args.mask_library = args.mask_library or (
            ROOT / "mask/release/duomask.wasm" if args.wasm_mask else args.library
        )
    engine = Segmenter(args.mask_library, wasm=args.wasm_mask).prepare(im)
    if args.boxes:
        selected = [(tuple(box), GENERIC, "region", None) for box in args.boxes]
    elif args.compact:
        d = MiniDetector(args.compact, threshold=args.threshold, library=args.library)
        selected = [
            (tuple(b[:4]), b.label, d.names[b.label], b.score) for b in d.detect(im)
        ]
    else:
        with Detector(
            args.model, preset=args.mode, threshold=args.threshold, library=args.library
        ) as d:
            labels = tuple(d.names)
            # Map COCO names through their semantic labels. Its numeric indices
            # have a different meaning. Use a generic prior for unknown classes.
            aliases = {
                "airplane": "aeroplane",
                "couch": "sofa",
                "potted_plant": "pottedplant",
                "tv": "tvmonitor",
                "motorcycle": "motorbike",
                "dining_table": "diningtable",
            }
            voc = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
            selected = []
            for b in d.detect(im):
                label = labels[b.label]
                key = aliases.get(label, label)
                prior = voc.index(key) if key in voc else GENERIC
                selected.append((tuple(b[:4]), prior, label, b.score))
    masks = [engine.segment(box, prior) for box, prior, _, _ in selected]
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = im.copy()
    rows = []
    for i, (instance, (_, _, name, score)) in enumerate(zip(masks, selected)):
        file = f"{i + 1:03}-{name}"
        full = instance.full()
        save(args.output / (file + "-mask.png"), full * 255)
        save(args.output / (file + "-cutout.png"), instance.cutout(im))
        rows.append(
            dict(
                label=name,
                score=score,
                xyxy=instance.xyxy,
                pixels=int(instance.bits.sum()),
                mask=file + "-mask.png",
                cutout=file + "-cutout.png",
            )
        )
    for i in reversed(range(len(masks))):
        m = masks[i]
        x, y, X, Y = m.xyxy
        region = overlay[y:Y, x:X]
        rgb = COLORS[i % len(COLORS)]
        index = m.bits != 0
        region[index] = np.rint(0.49 * region[index] + 0.51 * np.array(rgb)).astype("B")
        contours, _ = cv2.findContours(m.bits, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region, contours, -1, rgb, 2, cv2.LINE_AA)
    save(args.output / "overlay.png", overlay)
    record = dict(
        width=im.shape[1], height=im.shape[0], mask_raster=engine.raster, instances=rows
    )
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    (args.output / "instances.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out", dest="output", type=Path, required=True)
    p.add_argument(
        "--box",
        dest="boxes",
        nargs=4,
        action="append",
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
    )
    p.add_argument(
        "--mode", choices=("fast", "balanced", "detail", "quality"), default="quality"
    )
    models = p.add_mutually_exclusive_group()
    models.add_argument("--model", type=Path)
    for name in ("s10", "duo", "weave"):
        models.add_argument(
            "--" + name,
            dest="compact",
            action="store_const",
            const=name,
            help=f"Use the standalone {name} CPU detector",
        )
    p.add_argument("--threshold", type=float)
    p.add_argument("--library", type=Path)
    p.add_argument(
        "--wasm-mask",
        action="store_true",
        help="run the browser mask engine through wasmtime",
    )
    p.add_argument("--mask-library", type=Path)
    args = p.parse_args()
    if args.threshold is None:
        args.threshold = default_threshold(args.compact) if args.compact else 0.40
    try:
        run(args)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
