"""Evaluate the released mask engine with box prompts, or frozen detector predictions."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import cv2
import numpy as np
from mask_data import ROOT, annotation, items, NAMES
from data import dataset, ap_curve

sys.path.insert(0, str(ROOT / "python"))
from swiftmask import Segmenter, GENERIC, WASM

cv2.setNumThreads(1)


def scores(mask, key, idx, total):
    x, y, X, Y = mask.xyxy
    crop = idx[y:Y, x:X]
    hit = int(np.count_nonzero(mask.bits & (crop == key)))
    present = int(np.count_nonzero(mask.bits & (crop != 255)))
    base = int(np.count_nonzero(crop == key))
    return (
        hit / max(1, total + present - hit),
        base / max(1, total + int(np.count_nonzero(crop != 255)) - base),
        hit,
        present,
        total,
    )


def prompt(im, engine, ids, idx, generic):
    row = []
    for key, box in zip(ids, im.gt):
        label = int(box[4])
        mask = engine.segment(box[:4], GENERIC if generic else label)
        total = int(np.count_nonzero(idx == key))
        row.append((label, *scores(mask, key, idx, total)))
    return row


def automatic(im, engine, ids, idx, detections):
    # Keep every submitted detection. Pixels marked void cannot add to
    # either the intersection or the union, including for a box-only mask.
    out = []
    total = np.bincount(idx.ravel(), minlength=256)[ids]
    labels = im.gt[:, 4]
    for d in detections[np.argsort(-detections[:, 5], kind="stable")]:
        label = int(d[4])
        matches = labels == label
        if not matches.any():
            out.append((label, float(d[5]), [-1, 0.0, -1, 0.0]))
            continue
        mask = engine.segment(d[:4], label)
        x, y, X, Y = mask.xyxy
        truth = idx[y:Y, x:X]
        vals = []
        for pixels in (truth[mask.bits != 0], truth.ravel()):
            hist = np.bincount(pixels, minlength=256)
            area = len(pixels) - hist[255]
            inter = hist[ids] * matches
            overlaps = inter / np.maximum(1, total + area - inter)
            best = int(np.argmax(overlaps))
            vals.extend((best, float(overlaps[best])))
        out.append((label, float(d[5]), vals))
    return out


def summary(rows, counts):
    result = {}
    for where, key in enumerate(("mask", "filled_box")):
        per = []
        for c, _ in enumerate(NAMES):
            trace = []
            for predictions in rows:
                used = set()
                for label, score, match in predictions:
                    if c != label:
                        continue
                    k, ov = match[where * 2 : where * 2 + 2]
                    hit = ov > 0.50 and k not in used
                    trace.append((score, int(hit)))
                    if hit:
                        used.add(k)
            trace.sort(key=lambda q: -q[0])
            trace = np.asarray(trace).reshape(-1, 2)
            ap07, ap = ap_curve(trace[:, 1], 1 - trace[:, 1], int(counts[c]))
            per.append((ap07, ap))
        active = np.asarray(per)[counts > 0]
        result[key] = dict(
            map07=float(active[:, 0].mean()),
            integral_ap=float(active[:, 1].mean()),
            per_class_ap07=list(np.asarray(per)[:, 0]),
        )
    return result


def run(args):
    tests = items(args.year, args.split)
    if args.predictions and (args.year, args.split) != ("2007", "test"):
        raise ValueError("automatic scoring expects the VOC 2007 test prediction file")
    det = {}
    if args.predictions:
        records = dataset("test")
        with np.load(args.predictions) as archive:
            if len(archive["counts"]) != len(records) or archive["counts"].sum() != len(
                archive["detections"]
            ):
                raise ValueError("unexpected VOC prediction dimensions")
            det = dict(
                zip(
                    (im.name for im in records),
                    np.split(archive["detections"], np.cumsum(archive["counts"])[:-1]),
                )
            )
    local = threading.local()

    def one(item):
        if not hasattr(local, "engine"):
            local.engine = Segmenter(args.library, wasm=not args.native)
        im, ids, idx = annotation(item)
        engine = local.engine.prepare(im.pixels())
        if det:
            row = automatic(im, engine, ids, idx, det[im.name])
        else:
            row = prompt(im, engine, ids, idx, args.generic)
        return row, im.gt[:, 4].astype(int), min(engine.raster)

    now = time.monotonic()
    with ThreadPoolExecutor(args.jobs) as tp:
        rows, classes, sides = zip(*tp.map(one, tests))
    gt = np.bincount(np.concatenate(classes), minlength=20)
    kernel = args.library or (ROOT / "build/libswiftmask.so" if args.native else WASM)
    report = dict(
        dataset="VOC" + args.year,
        split=args.split,
        exclude_2007_prefix=args.year == "2012",
        images=len(rows),
        instances=int(gt.sum()),
        per_class_count=gt.tolist(),
        classes=NAMES,
        mask_program=Path(kernel).name,
        mask_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
        min_processed_side=min(sides),
        ignored_pixel=255,
    )
    if min(sides) < 320:
        raise AssertionError("unexpected mask raster")
    if det:
        report.update(
            protocol="Automatic instance masks on the VOC segmentation subset. Same class, mask IoU > 0.5, score order, at most one match per label instance. Not bbox AP.",
            detections=sum(map(len, rows)),
            prediction_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
            **summary(rows, gt),
        )
        print(
            "mask vs filled box mAP",
            report["mask"]["map07"],
            report["filled_box"]["map07"],
        )
    else:
        c, q, box, tp, area, total = np.asarray([r for group in rows for r in group]).T
        report.update(
            protocol="Unweighted mean over visible instances with tight half-open ground truth mask boxes. No detector used.",
            label_hint="generic" if args.generic else "VOC ground truth class",
            mean_iou=float(q.mean()),
            median_iou=float(np.median(q)),
            box_mean_iou=float(box.mean()),
            above_half=float((q > 0.5).mean()),
            empty=int((area == 0).sum()),
            per_class_mean_iou=[
                float(q[c == i].mean()) if gt[i] else None for i in range(20)
            ],
        )
        print("prompt vs filled box mean IoU", q.mean(), box.mean())
    print(
        "images",
        len(rows),
        "instances",
        gt.sum(),
        "seconds",
        round(time.monotonic() - now, 2),
    )
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
        args.save.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year", choices=("2007", "2012"), default="2007")
    p.add_argument("--split", default="test")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--native", action="store_true")
    p.add_argument("--library", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generic", action="store_true")
    mode.add_argument("--predictions", type=Path)
    p.add_argument("--save", type=Path)
    run(p.parse_args())
