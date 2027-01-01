"""Independent global-list AP check plus matched recall by object size.

Input is a prediction NPZ emitted by eval_voc.py and the corresponding JSON.
Does not invoke the primary evaluate() or IoU routines.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import NAMES, dataset


def verify(path, report, images, trace=None, cut=40):
    a = np.load(path)
    rows = a["detections"].astype(np.float64)
    ids = np.repeat(np.arange(len(images)), a["counts"])
    assert len(rows) == len(ids)
    positives = np.zeros(20, dtype=int)
    groups = [[], [], []]
    lookup = {}
    for j, im in enumerate(images):
        for x, y, X, Y, c, d in im.gt.tolist():
            if not d:
                positives[int(c)] += 1
            f = ((X - x) * (Y - y)) ** 0.5 / max(im.width, im.height)
            tag = 0 if f < 0.12 else 1 if f < 0.32 else 2
            if not d:
                groups[tag].append((j, int(c)))
            lookup.setdefault((j, int(c)), []).append([x, y, X, Y, d, tag, False])
    tp = [[] for _ in NAMES]
    # A signed, one-based image index for each ranked non-ignored box
    # suffices to reconstruct the precision-recall curves under resampling.
    ranks = [[] for _ in NAMES] if trace is not None else None
    # Compare at a common threshold within each archive. Store counts,
    # never pixels. Use the same float32 boundary as the primary evaluator.
    if trace is not None:
        counts = np.zeros((len(images), 7), dtype="<i2")
        for group_id, group in enumerate(groups):
            for photo_id, _ in group:
                counts[photo_id, group_id] += 1
        trace[f"counts_{cut:03d}"] = counts
        at_cut = float(np.float32(cut / 100))
    at_score = np.zeros((20, 2), int)
    got = np.zeros(3, int)
    for l in np.argsort(-rows[:, 5], kind="stable"):
        j = ids[l]
        x, y, X, Y, c, score = rows[l].tolist()
        c = int(c)
        assert (
            -1.0e-3 <= x < X <= images[j].width + 1.0e-3
            and -1.0e-3 <= y < Y <= images[j].height + 1.0e-3
        )
        assert 0 <= score <= 1 and 0 <= c < 20
        best = None
        best_iou = 0.50
        for gt in lookup.get((j, c), ()):
            a, b, A, B = gt[:4]
            inter = max(0, min(A, X) - max(a, x)) * max(0, min(B, Y) - max(b, y))
            ov = inter / ((A - a) * (B - b) + (X - x) * (Y - y) - inter)
            if ov > best_iou:
                best_iou, best = ov, gt
        if best and best[4]:
            continue
        correct = best is not None and not best[-1]
        if correct:
            best[-1] = True
        tp[c].append(correct)
        if ranks is not None:
            ranks[c].append((int(j) + 1) * (1 if correct else -1))
            if score >= at_cut:
                counts[j, 3 + best[5] if correct else 6] += 1
        if score >= report["threshold"]:
            at_score[c, int(correct)] += 1
            if correct:
                got[best[5]] += 1
    aps = []
    for c, hits in enumerate(tp):
        count = np.cumsum(hits)
        prec = count / np.arange(1, 1 + len(hits))
        aps.append(
            sum(
                prec[count * 10 >= positives[c] * k].max(initial=0.0) for k in range(11)
            )
            / 11
        )
    ref = report["ranking"]
    assert positives.tolist() == ref["totals"]
    diff = float(np.max(np.abs(np.array(aps) - ref["per_class_ap07"])))
    if diff > 1.0e-5:
        raise AssertionError((diff, aps, ref["per_class_ap07"]))
    if trace is not None:
        if len(images) > 32767:
            raise ValueError("Too many image indices for int16")
        trace["ranks"] = np.array([v for row in ranks for v in row], dtype="<i2")
        trace["lengths"] = np.array([len(row) for row in ranks], dtype="<i4")
    point = report["operating_point"]
    assert (
        at_score[:, 1].tolist() == point["tp"]
        and at_score[:, 0].tolist() == point["fp"]
    )
    result = {
        "model": report["model"],
        "preset": report["preset"],
        "threshold": report["threshold"],
        "images": len(images),
        "map07": float(np.mean(aps)),
        "max_ap_error": diff,
        "tp": int(at_score[:, 1].sum()),
        "fp": int(at_score[:, 0].sum()),
        "non_difficult": int(positives.sum()),
        "by_size": {},
    }
    for i, key in enumerate(["below_0.12", "0.12_to_0.32", "0.32_and_above"]):
        result["by_size"][key] = dict(
            n=len(groups[i]), hits=int(got[i]), recall=float(got[i] / len(groups[i]))
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--web-threshold",
        action="store_true",
        help="Use the website's stored threshold and counts for a native model.",
    )
    p.add_argument("--save", type=Path)
    cfg = p.parse_args()
    summary = json.loads((cfg.report or cfg.npz.with_suffix(".json")).read_text())
    if cfg.web_threshold:
        summary.update(
            threshold=summary["web_threshold"], operating_point=summary["web_point"]
        )
    answer = verify(cfg.npz, summary, dataset(summary["split"])[: summary["images"]])
    print(answer)
    if cfg.save:
        cfg.save.write_text(json.dumps(answer, indent=2) + "\n")
