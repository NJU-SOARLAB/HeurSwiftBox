"""Paired image-level 95% percentile intervals for VOC 2007 box and mask mAP@50."""

import argparse
import json

import numpy as np
from suite import INTERNAL, WORK, images, results, write_json
from reference import FILES, SEG_NETS
from score import OUT, V_IDS, category_indices, paired, relabel
from data import iou
from paired import score as weighted_ap

SEED = 498213
DRAWS = 2000


def matching(photos, name):
    table = category_indices(V_IDS)
    rows = [[] for _ in range(20)]
    for index, (photo, boxes) in enumerate(
        zip(photos, paired(photos, name, "voc07"), strict=True)
    ):
        det = relabel(boxes, table)
        gt = photo.gt
        overlap = iou(det, gt)
        overlap[det[:, None, 4] != gt[None, :, 4]] = -1
        matched = set()
        for i, box in enumerate(det):
            j = int(np.argmax(overlap[i])) if len(gt) else -1
            hit = j >= 0 and overlap[i, j] > 0.50
            if hit and gt[j, 5]:
                continue
            rows[int(box[4])].append((float(box[5]), index, hit and j not in matched))
            if hit:
                matched.add(j)
    return ranked(rows)


def mask_matching(photos, name):
    # Independent check against masks.py. Here we compare full binary RLE
    # masks with pycocotools after removing the unknown VOC boundary pixels.
    from pycocotools import mask as rle
    from masks import cached_masker

    boxes = dict(results(name, "voc07"))
    table = category_indices(V_IDS)
    rows = [[] for _ in range(20)]
    prepare = cached_masker(name)
    for index, (im, ids, labels) in enumerate(photos):
        det = boxes[im.name]
        cats = table[det[:, 4].astype("i")]
        predict = prepare(im.pixels(), det)
        for cat in sorted(set(cats) - {-1}):
            truth = [
                rle.encode(np.asfortranarray(labels == key, dtype="u1"))
                for key, target in zip(ids, im.gt, strict=True)
                if target[4] == cat
            ]
            used = set()
            for i in np.flatnonzero(cats == cat):
                hit = False
                if truth:
                    bits = predict(i).full()
                    bits[labels == 255] = 0
                    packed = rle.encode(np.asfortranarray(bits))
                    overlaps = rle.iou([packed], truth, [0] * len(truth))[0]
                    j = int(overlaps.argmax())
                    if overlaps[j] > 0.5 and j not in used:
                        used.add(j)
                        hit = True
                rows[cat].append((float(det[i, 5]), index, hit))
    return ranked(rows)


def ranked(rows):
    trace = []
    for entries in rows:
        hits = np.array(entries).reshape(-1, 3)
        hits = hits[np.argsort(-hits[:, 0], kind="stable")]
        trace.append((hits[:, 1].astype("i"), hits[:, 2].astype(bool)))
    return trace


def run(models, task="box"):
    if task == "mask":
        from mask_data import annotation, items

        records = [annotation(item) for item in items("2007", "test")]
        photos = [entry[0] for entry in records]
    else:
        photos = images("voc07")
    truths = np.stack(
        [
            np.bincount(p.gt[p.gt[:, 5] == 0, 4].astype(int), minlength=20)
            for p in photos
        ]
    ).astype("i")
    n = len(photos)
    draws = np.empty((DRAWS + 1, len(models)))
    for i, name in enumerate(models):
        rng = np.random.default_rng(SEED)
        trace = (
            mask_matching(records, name) if task == "mask" else matching(photos, name)
        )
        for j in range(DRAWS + 1):
            w = (
                np.bincount(rng.integers(n, size=n), minlength=n).astype("i")
                if j
                else np.ones(n, dtype="i")
            )
            draws[j, i] = weighted_ap(trace, w, w @ truths)[0]
        path = OUT / name / f"voc07-{task}.json"
        if path.exists():
            ref = json.loads(path.read_text())[0]["metrics"]["AP50"]
            np.testing.assert_allclose(draws[0, i], ref, rtol=0, atol=1e-12)
        print(name, draws[0, i], np.quantile(draws[1:, i], [0.025, 0.975]), flush=True)

    def interval(values):
        return [values[0], *np.quantile(values[1:], [0.025, 0.975])]

    return dict(
        metric=f"VOC 2007 11-point {task} AP50",
        draws=DRAWS,
        seed=SEED,
        method=f"Resample {n:,} photographs with replacement. Identical draws for every model. Omit classes without eligible targets within each draw. Each triple is the observed score, 2.5th and 97.5th percentiles. Differences are row minus column.",
        scores={m: interval(draws[:, i]) for i, m in enumerate(models)},
        differences={
            m: {
                r: interval(draws[:, i] - draws[:, j])
                for j, r in enumerate(models)
                if r != m
            }
            for i, m in enumerate(models)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=[*INTERNAL, *FILES])
    p.add_argument("--task", choices=["box", "mask"], default="box")
    args = p.parse_args()
    names = [
        k for k in args.models if args.task == "box" or k in INTERNAL or k in SEG_NETS
    ]
    path = "bootstrap.json" if args.task == "box" else "bootstrap-mask.json"
    write_json(WORK / path, run(names, args.task))
