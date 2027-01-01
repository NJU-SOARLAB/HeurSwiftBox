"""Fit a paired local descriptor dictionary on the training partition."""

import numpy as np
from symmetry import diagonalize, paired_kmeans, PARITY, PERM
from threadpoolctl import threadpool_limits
from ridge import backend
from concurrent.futures import ThreadPoolExecutor
from data import dataset, WORK
from export import quantized
import _sb, time, os, argparse


def build(k, bits=5, images=6500, patches=114, size=304, seed=83, whiten=0.875):
    rng = np.random.default_rng(seed)
    photos = dataset("cofit" if os.getenv("SB_COCO") == "1" else "12trainval")
    picks = rng.choice(len(photos), images, replace=False)

    def one(i):
        return _sb.Scene(photos[i].pixels(bool(i % 2)), size, 0).patches(
            patches, int(i + seed)
        )

    start = time.monotonic()
    with ThreadPoolExecutor(9) as pool:
        x = np.concatenate(list(pool.map(one, picks)))
    print("patches", x.shape, round(time.monotonic() - start, 1), flush=True)
    scale = np.tile(
        np.array(
            [0.76] * 8 + [1] * 8 + [0.13, 0.31, 0.31, 0.25, 0.38, 0.63, 0.42, 0], "f"
        ),
        16,
    )
    with threadpool_limits(8):
        p, mean = diagonalize(x, scale, whiten)
        pre = p.copy()
        blob, _ = quantized(pre[1:].T, bits)
        # Fit to the actual half-precision scales and packed coefficients.
        steps = np.frombuffer(blob, "<f2", count=32).astype("f")
        z = np.unpackbits(
            np.frombuffer(blob, "u1", offset=64), bitorder="little"
        ).reshape(-1, bits) @ (1 << np.arange(bits))
        z = z.reshape(32, 384) - (1 << (bits - 1))
        p[1:] = z.T * steps
        ix = np.arange(384).reshape(4, 4, 24)
        left = ix[:, :2].ravel()
        right = ix[:, 3:1:-1][:, :, PERM].ravel()
        assert np.array_equal(p[1:][right], p[1:][left] * PARITY)
        p[0] = -mean @ p[1:]
        p[0, 16:] = 0
        reduced = x @ (p[1:] / np.where(scale == 0, 1, scale)[:, None])
    del x
    reduced *= np.sqrt(32 / (1 + (reduced**2).sum(axis=1)[:, None]))
    c, s = paired_kmeans(reduced, k, 55, backend(), rng)
    np.savez(WORK / "vs.npz", pca=p, prequant=pre, centres=c, invstd=s, bits=bits)
    print("done", k, bits, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--bits", type=int, choices=range(4, 9), required=True)
    p.add_argument("--images", type=int, default=6500)
    p.add_argument("--patches", type=int, default=114)
    p.add_argument("--size", type=int, default=304)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--whiten", type=float, default=0.875)
    cfg = p.parse_args()
    if not 2 <= cfg.k <= 512 or cfg.k % 2:
        p.error("k must be even and between 2 and 512")
    build(**vars(cfg))
