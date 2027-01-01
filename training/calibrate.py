"""Fit a small correction to the odds of fused detections on training data only."""

import argparse, threading, time, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from data import dataset, iou, NAMES
from entropy import append

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from swiftbox import Detector

cv2.setNumThreads(1)


def features(im, boxes):
    # Shared shape and competition features followed by nine per-class terms.
    d = np.array(
        [[q.x0, q.y0, q.x1, q.y1, q.label, q.score] for q in boxes], dtype="f"
    ).reshape(-1, 6)
    score = d[:, 5]
    label = d[:, 4].astype(int)
    eye = np.eye(len(NAMES), dtype="f")[label]
    w = (d[:, 2] - d[:, 0]) / im.width
    h = (d[:, 3] - d[:, 1]) / im.height
    x = np.abs((d[:, 2] + d[:, 0]) / (2 * im.width) - 0.5)
    y = (d[:, 3] + d[:, 1]) / (2 * im.height)
    r = np.sqrt(w * h)
    a = w / (w + h)
    same = label[:, None] == label
    peers = np.where(same, 0.0, score)
    other = peers.max(1, initial=0)
    total = score.sum() - score
    rival = (peers * iou(d, d)).max(1, initial=0)
    np.fill_diagonal(same, False)
    match = np.where(same, score, 0.0).max(1, initial=0)
    p = np.clip(score, 1.0e-7, 1 - 1.0e-7)
    X = [
        np.log(p / (1 - p)),
        w,
        h,
        r,
        a,
        x,
        y,
        np.abs(y - 0.5),
        w * h,
        np.abs(a - 0.5),
        match,
        other,
        rival,
        total,
        rival / (p + 0.04),
        total / (1 + total),
        match / (p + 0.04),
        p > match,
        eye,
    ]
    X.extend([eye * t[:, None] for t in (r, a, y, x, rival, total, match, p)])
    gt = im.gt
    if len(NAMES) == 80:
        gt = gt[gt[:, 5] == 0]
    ol = iou(d, gt)
    ol[d[:, None, 4] != gt[None, :, 4]] = 0
    hit = ol.max(1, initial=0)
    mat = sparse.csr_matrix(np.column_stack(X).astype("f"))
    if len(NAMES) == 20:
        # One learned co-occurrence coefficient for each ordered pair of
        # classes. Use only the maximum uncorrected score of a different
        # category in this frame. No dependence on the display threshold.
        peak = np.zeros(20, "f")
        np.maximum.at(peak, label, score)
        values = peak[None, :] * (1 - eye)
        indices = 20 * label[:, None] + np.arange(20)
        block = sparse.csr_matrix(
            (values.ravel(), indices.ravel(), np.arange(len(d) + 1) * 20),
            shape=(len(d), 400),
        )
        block.eliminate_zeros()
        mat = sparse.hstack([mat, block], format="csr")
    return mat, np.clip((hit - 0.5) / 0.14 + 0.5, 0.0, 1.0)


def shared_calibration():
    """Retain every eligible photo, including scenes without any target class."""
    import extra

    ims = dataset("cocal")
    distances = extra.dedup(ims)
    keep = []
    for im, d in zip(ims, distances):
        if d <= 7:
            continue
        labels = extra.lookup[im.gt[:, 4].astype(int)]
        ok = (labels >= 0) & (im.gt[:, 5] == 0)
        im.gt = im.gt[ok].copy()
        im.gt[:, 4] = labels[ok]
        keep.append(im)
    print(
        len(keep),
        "cross-domain images,",
        sum(not len(im.gt) for im in keep),
        "without noncrowd targets",
        flush=True,
    )
    return keep


def blend(original, shared):
    # Shared geometry changes least. The per-class offsets depend much
    # more on how often a category occurs in a general scene.
    fraction = np.repeat(np.array([0.15, 0.50, 0.35], np.float32), [18, 20, 560])
    return original + fraction * (shared - original)


def collect(args, cross=False):
    ims = (
        shared_calibration()
        if cross
        else dataset("cocal" if len(NAMES) == 80 else "07train")
    )
    library = args.cross_library if cross else args.library
    local = threading.local()

    def one(im):
        if not hasattr(local, "det"):
            local.det = Detector(args.source, "quality", 0.003, library=library)
        return features(im, local.det.detect(im.pixels())[:160])

    now = time.monotonic()
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(one, ims):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(
                    len(rows),
                    "images",
                    round(time.monotonic() - now, 1),
                    "s",
                    flush=True,
                )
    x, y = zip(*rows)
    return sparse.vstack(x, format="csr"), np.concatenate(y)


def fit(x, y, reg):
    # The original log-odds are an offset with a fixed coefficient of one.
    # Only the residual on the remaining features is fitted.
    raw = x[:, 0].toarray().ravel().astype("d")
    x = x[:, 1:].astype("d")
    mu = np.asarray(x.mean(0)).ravel()
    var = np.asarray(x.multiply(x).mean(0)).ravel() - mu * mu
    unit = np.sqrt(np.maximum(var, 1.0e-4))
    # Class-pair terms are sparse on the training set and need more
    # regularization than the shared geometry and competition cues.
    if len(NAMES) == 20:
        unit[197:] *= 2.7
    z = x.multiply(1 / unit).tocsr()
    offset = mu / unit
    y = y.astype("d")

    def loss(w):
        p = z @ w[1:] + (w[0] - offset @ w[1:]) + raw
        diff = expit(p) - y
        value = np.logaddexp(0.0, p).sum() - p @ y + reg * (w @ w) * 0.5
        return value, np.r_[diff.sum(), z.T @ diff - offset * diff.sum()] + reg * w

    sol = minimize(
        loss,
        np.zeros(z.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 95, "ftol": 1.0e-8},
    )
    if not np.isfinite(sol.fun):
        raise RuntimeError("nonfinite fit")
    w = sol.x[1:] / unit
    return np.r_[sol.x[0] - mu @ w, w].astype("e").astype("f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument(
        "--cross-library",
        type=Path,
        help="Training-only library that returns raw, resolution-weighted votes",
    )
    p.add_argument("--reg", type=float, default=42.0)
    p.add_argument(
        "--cross-weight",
        type=float,
        default=1.0,
        help="Scale the cross-domain interpolation",
    )
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--pack-only", action="store_true")
    args = p.parse_args()
    raw = args.source.read_bytes()
    assert raw[:4] == b"SBX8"
    if not args.pack_only:
        a, b = collect(args)
        with threadpool_limits(1):
            selected = fit(a, b, args.reg)
        if args.cross_library:
            if len(NAMES) != 20:
                p.error("shared calibration requires 20 classes")
            a, b = collect(args, cross=True)
            with threadpool_limits(1):
                mixed = blend(selected, fit(a, b, 260.0))
                selected = selected + args.cross_weight * (mixed - selected)
        raw = append(raw, selected)
    args.output.write_bytes(raw)
    print(args.output, len(raw), "bytes")
