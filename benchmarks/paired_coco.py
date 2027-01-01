"""Paired image bootstrap for COCO and COCO-ReM box and mask AP50.

Reuse COCOeval's ranked, non-ignored per-image matches after each category's
maxDets truncation. Give every prediction and target its image's draw weight.
Equal scores keep the original stable order. Do not resample individual boxes.
"""

import argparse
import json
from time import monotonic

import numpy as np

from suite import WORK, INTERNAL, detector_files, digest, write_json
from score import OUT, coco_score, selections
from reference import FILES, SEG_NETS
from uncertainty import DRAWS, SEED


CACHE = WORK / "bootstrap-coco"
GRID = np.linspace(0.0, 1.0, 101)


def image_weights(n, draws=DRAWS):
    w = np.empty((draws + 1, n), dtype=np.uint16)
    w[0] = 1
    rng = np.random.default_rng(SEED)
    for i in range(1, len(w)):
        w[i] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w


def cat_ap(trace, w):
    """One category at IoU 0.50. Ignore absent classes for each individual draw."""
    owners, hits, positives = trace
    active = np.flatnonzero(positives)
    total = w[:, active].astype("i") @ positives[active]
    ap = np.zeros(len(w))
    ap[total == 0] = np.nan
    if not hits.any():
        return ap
    # Remove negatives following the final hit. They cannot change the
    # interpolated precision envelope. A repeated hit peaks at its last copy.
    end = np.flatnonzero(hits)[-1] + 1
    ranks = np.flatnonzero(hits[:end])
    ids = owners[:end]
    for j, (n, weights) in enumerate(zip(total, w, strict=True)):
        if not n:
            continue
        counts = weights[ids]
        tp = counts[ranks]
        keep = tp > 0
        if not keep.any():
            continue
        matched = np.cumsum(tp[keep], dtype="i")
        through = np.cumsum(counts, dtype="i")[ranks[keep]]
        precision = matched / (through + np.spacing(1))
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        index = np.searchsorted(matched / n, GRID)
        ap[j] = envelope[index[index < len(envelope)]].sum() / len(GRID)
    return ap


def path(model, split, task):
    return CACHE / f"{model}-{split}-{task}.npz"


def calculate(model, split, task, weights):
    t = monotonic()
    target = path(model, split, task)
    trace = {}
    fresh = coco_score(model, split, task, trace)
    frozen = json.loads((OUT / model / f"{split}-{task}.json").read_bytes())
    assert [x["metrics"] for x in fresh] == [x["metrics"] for x in frozen]
    # Share per-category replicates between the common and full views.
    ap = {c: cat_ap(part, weights) for c, part in trace.items()}
    results = {}
    views = selections(model, split)
    for row in frozen:
        view = row["view"]
        assert row["photos"] == weights.shape[1] == 5000
        assert row["program"] == digest(*detector_files(model))
        values = np.nanmean([ap[c] for c in views[view]], axis=0)
        np.testing.assert_allclose(
            values[0], row["metrics"]["AP50"], atol=1e-12, rtol=0
        )
        assert np.isfinite(values).all()
        results[view] = values
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part.npz")
    np.savez_compressed(tmp, **results, seed=SEED, program=row["program"])
    tmp.replace(target)
    print(
        split,
        task,
        model,
        round(results["common"][0] * 100, 4),
        round(monotonic() - t, 2),
        "s",
        flush=True,
    )


def allowed(task):
    return [
        m
        for m in (*INTERNAL, *FILES)
        if task == "box" or m in INTERNAL or m in SEG_NETS
    ]


def interval(v):
    return [float(v[0]), *np.quantile(v[1:], [0.025, 0.975]).tolist()]


def assemble():
    result = {}
    for split in ("coco", "rem"):
        for task in ("box", "mask"):
            scopes = {"common": {}, "full": {}}
            for model in allowed(task):
                with np.load(path(model, split, task), allow_pickle=False) as saved:
                    assert saved["seed"].item() == SEED
                    assert saved["program"].item() == digest(*detector_files(model))
                    for view in selections(model, split):
                        a = saved[view]
                        assert a.shape == (DRAWS + 1,) and np.isfinite(a).all()
                        scopes[view][model] = a
            for view, values in scopes.items():
                result[f"{split}-{task}-{view}"] = dict(
                    scores={k: interval(v) for k, v in values.items()},
                    differences={
                        k: {m: interval(v - x) for m, x in values.items() if m != k}
                        for k, v in values.items()
                    },
                )
    write_json(
        WORK / "coco-intervals.json",
        dict(
            metric="AP50",
            seed=SEED,
            draws=DRAWS,
            groups=result,
            method="Paired 5,000-image bootstrap with replacement. Weight COCOeval's ranked TP/FP and eligible targets together by original image, preserving stable ties. Retain only classes with ground truth in each draw. Triples are observed, 2.5th and 97.5th percentiles. Differences are row minus column.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=allowed("box"))
    p.add_argument(
        "--splits", nargs="+", choices=("coco", "rem"), default=["coco", "rem"]
    )
    p.add_argument(
        "--tasks", nargs="+", choices=("box", "mask"), default=["box", "mask"]
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--collect", action="store_true", help="only check and merge all completed work"
    )
    opt = p.parse_args()
    if not opt.collect:
        w = image_weights(5000)
        for task in opt.tasks:
            for model in opt.models or allowed(task):
                if model not in allowed(task):
                    continue
                for split in opt.splits:
                    if not opt.resume or not path(model, split, task).exists():
                        calculate(model, split, task, w)
    if opt.collect or (
        not opt.models and len(set(opt.splits)) == len(set(opt.tasks)) == 2
    ):
        assemble()
