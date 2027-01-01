"""Check a 20-class native engine on the final part of COCO train2017's reserved development IDs."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "python")]
os.environ.update(SB_COCO="0", SB_COCO_LIMIT="0", SB_COCO_FROM="60000")
from data import dataset, evaluate
from eval_voc import detect
import extra


def assess(images, output):
    # This is the VOC development metric, even though the photos are from
    # COCO. For official COCO metrics on val2017 use eval_coco.py instead.
    score, trace = evaluate(images, output, verbose=False, details=True)
    absent = [boxes for im, boxes in zip(images, output) if not len(im.gt)]
    truth = sum(score["totals"])
    scores = np.concatenate([row[row[:, 1] > 0, 0] for row in trace])
    target = int(truth * 0.133)
    if len(scores) < target:
        raise ValueError("not enough matches to compare at 13.3% recall")
    cut = np.sort(scores)[-target]

    def point(threshold):
        hits = evaluate(images, output, min_score=threshold, verbose=False)
        alarms = [int(np.sum(boxes[:, 5] >= threshold)) for boxes in absent]
        return dict(
            threshold=float(threshold),
            precision=hits["precision"],
            recall=hits["recall"],
            tp=sum(hits["tp"]),
            fp=sum(hits["fp"]),
            empty_with_detection=sum(n > 0 for n in alarms),
            empty_detections=sum(alarms),
        )

    return dict(
        images=len(images),
        objects=truth,
        empty_images=len(absent),
        map07=score["map07"],
        integral_ap=score["map"],
        fixed=point(0.40),
        matched_recall=point(cut),
    )


def run(cfg):
    records = dataset("codev")
    assert len(records) == 2899
    for im in records:
        assert int(im.name) % 20 == 1
        labels = extra.lookup[im.gt[:, 4].astype(int)]
        im.gt = im.gt[labels >= 0].copy()
        im.gt[:, 4] = labels[labels >= 0]
    out, _ = detect(records, cfg)
    stats = assess(records, out)
    stats.update(
        split="train2017 after the first 60000 JPEGs, image id modulo 20 = 1",
        metric="20 common classes, VOC-style matching at IoU > 0.5. Crowd treated as difficult. Not official COCO AP.",
        model_sha256=hashlib.sha256(cfg.model.read_bytes()).hexdigest(),
    )
    message = json.dumps(stats, indent=2)
    print(message)
    if cfg.save:
        cfg.save.write_text(message + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "models/swiftbox.sbx")
    p.add_argument("--lib", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--save", type=Path)
    p.set_defaults(
        preset="quality",
        size=None,
        candidates=None,
        density=None,
        nms=None,
        profile=False,
    )
    run(p.parse_args())
