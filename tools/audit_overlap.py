"""Sensitivity check for approximate training/test overlap on VOC 2007.

Uses just decoded pixels to screen. All ground truth and detections are
retained for the main evaluation, including images flagged by this check.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import dataset, evaluate
import extra


def fingerprint(photos, workers, both=False):
    def one(photo):
        bgr = photo.pixels()
        a = extra.signature(bgr)
        if both:
            return a, extra.signature(bgr[:, ::-1])
        return a

    with ThreadPoolExecutor(workers) as pool:
        return np.asarray(list(pool.map(one, photos)), dtype="<u8")


def nearest(query, sample):
    values = np.empty(len(query), dtype=np.uint8)
    for i in range(0, len(query), 32):
        score = np.bitwise_count(query[i : i + 32, :, None] ^ sample)
        values[i : i + 32] = score.min(axis=(1, 2))
    return values


def audit(cfg):
    photos = dataset("test")
    report = json.loads(cfg.predictions.with_suffix(".json").read_text())
    assert len(photos) == report["images"] == 4952 and report["split"] == "test"
    with np.load(cfg.predictions) as pred:
        counts = pred["counts"]
        assert len(counts) == len(photos) and counts.sum() == len(pred["detections"])
        det = np.split(pred["detections"], counts.cumsum()[:-1])
    query = fingerprint(photos, cfg.jobs, True)
    groups = [("voc", dataset("fit")), ("extra", extra.read())]
    if cfg.calibration:
        # Only calibration photos that pass the same screening used for fitting.
        pool = dataset("cocal")
        keep = extra.dedup(pool) > 7
        groups.append(("cocal", [im for im, ok in zip(pool, keep) if ok]))
    summary = dict(
        model_then_wasm_sha256=report["build_hash"],
        split="VOC 2007 test",
        procedure="32x32 grayscale, top-left 8x8 DCT median bits. Minimum Hamming distance to a training photo over both orientations of the test photo. Similarity is a screening heuristic, not proof of identity.",
        training={},
        results=[],
    )
    distances = np.full(len(photos), 64, dtype=np.uint8)
    for tag, candidates in groups:
        print(tag, len(candidates), flush=True)
        f = fingerprint(candidates, cfg.jobs)
        d = nearest(query, f)
        summary["training"][tag] = dict(
            images=len(candidates),
            signature_sha256=hashlib.sha256(f.tobytes()).hexdigest(),
            test_within_7=int((d <= 7).sum()),
        )
        distances = np.minimum(distances, d)
    for limit in [-1, 0, 3, 7]:
        take = np.flatnonzero(distances > limit)
        stats = evaluate(
            [photos[i] for i in take], [det[i] for i in take], verbose=False
        )
        if limit < 0:
            assert abs(stats["map07"] - report["ranking"]["map07"]) < 1e-10
        summary["results"].append(
            dict(
                excluded_distance_at_most=limit,
                images=len(take),
                positives=sum(stats["totals"]),
                map07=stats["map07"],
                integral_ap=stats["map"],
            )
        )
    print(summary["results"])
    cfg.save.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--save", type=Path, required=True)
    audit(parser.parse_args())
