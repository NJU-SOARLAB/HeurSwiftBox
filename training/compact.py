"""Compress the class templates using the empirical covariance of training windows."""

import argparse
import ctypes as ct
import time
from pathlib import Path

import numpy as np
from data import WORK
from ridge import backend, host
from samples import load
from threadpoolctl import threadpool_limits


def round_codes(w, bits, ternary=False):
    maximum = 1 if ternary else (3 if bits == 2 else 2 ** (bits - 1) - 1)
    r = np.maximum(np.max(np.abs(w), axis=-1) / maximum, 1e-9)
    best = np.full(r.shape, np.inf)
    s = r.copy()
    codes = np.zeros_like(w, np.int8)
    for frac in np.arange(1.1, 0.25, -0.04):
        a = w / (r * frac)[..., None]
        if bits == 2:
            u = 2 * np.rint((a + 3) * 0.5) - 3
        else:
            u = np.rint(a)
        u = u.clip(-maximum, maximum)
        d = (u * w).sum(-1) / np.maximum((u * u).sum(-1), 1.0)
        e = np.square(w - d[..., None] * u).sum(-1)
        update = e < best
        s[update] = d[update]
        codes[update] = u[update]
        best = np.minimum(e, best)
    return np.ascontiguousarray(s, dtype=np.float32), np.ascontiguousarray(
        codes, dtype=np.int8
    )


def quantize(cfg):
    begin = time.monotonic()
    raw = np.load(WORK / (cfg.source + ".npz"))
    w = raw["W"].copy()
    b = raw["b"].copy()
    x, _ = load(cfg.cache)
    x = np.asarray(x[: cfg.samples], np.float32)
    x = np.ascontiguousarray(np.concatenate([x[:, :768], x[:, 816:]], 1))
    mean = x.mean(0)
    x -= mean
    w0 = np.ascontiguousarray(np.vstack([w[:768], w[816:]]).T)
    k, d = w0.shape
    s, q = round_codes(w0.reshape(k, -1, 64), cfg.bits, cfg.ternary)
    if cfg.zero_limit > 0.5:
        # The first twelve blocks encode the 8 x 4 x 24 mirrored root.
        # Keep those unchanged. A larger dead zone in the local word
        # templates trades reconstruction error for a shorter rANS stream.
        s[:, 12:] *= 1.0 + (cfg.zero_limit - 0.5) * 1.2
        value = w0.reshape(k, -1, 64)[:, 12:] / s[:, 12:, None].clip(min=1.0e-12)
        q[:, 12:] = np.where(np.abs(value) < cfg.zero_limit, 0, np.sign(value)).astype(
            "b"
        )

    def unpack():
        return (s[..., None] * q).reshape(w0.shape)

    with threadpool_limits(6):
        print(
            "rounding RMSE", np.mean(np.std(x @ (w0 - unpack()).T, axis=0)), flush=True
        )
        if cfg.loops:
            xp = backend()
            a = xp.asarray(x)
            gram = np.ascontiguousarray(host((a.T @ a) / len(a)))
            del a
            diag = gram.ravel()[:: d + 1]
            diag += cfg.reg * diag + 1.0e-7
            lib = ct.CDLL(
                str(Path(__file__).resolve().parents[1] / "build" / "rounding.so")
            )
            lib.refine_codes.argtypes = (
                [ct.c_int] * 5 + [ct.c_void_p] * 4 + [ct.c_float]
            )
            lib.refine_codes.restype = None
            lib.refine_codes(
                d,
                k,
                1 if cfg.ternary else cfg.bits,
                cfg.loops,
                cfg.jobs,
                gram.ctypes.data,
                w0.ctypes.data,
                s.ctypes.data,
                q.ctypes.data,
                cfg.zero_limit,
            )
        assert np.isfinite(s).all()
        s = s.astype(np.float16).astype(np.float32)
        v = unpack()
        print(
            "refined RMSE",
            np.mean(np.std(x @ (w0 - v).T, axis=0)),
            round(time.monotonic() - begin, 2),
            flush=True,
        )
    b += mean @ (w0 - v).T
    w[:768] = v.T[:768]
    w[816:] = v.T[768:]
    np.savez(WORK / (cfg.save + ".npz"), W=w, b=b, scale=s, codes=q, bits=cfg.bits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="fn")
    p.add_argument("--source", default="n1")
    p.add_argument("--save", default="n2")
    p.add_argument("--bits", type=int, choices=range(2, 9), default=2)
    p.add_argument("--reg", type=float, default=0.24)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument(
        "--zero-limit",
        type=float,
        default=0.5,
        help="Relative zero threshold for ternary local descriptors",
    )
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--samples", type=int, default=24576)
    p.add_argument(
        "--ternary",
        action="store_true",
        help="use -1, 0, 1 in a three-bit alphabet before entropy coding",
    )
    args = p.parse_args()
    if args.ternary and args.bits != 3:
        p.error("--ternary requires --bits 3")
    if not 0.5 <= args.zero_limit < 1 or (not args.ternary and args.zero_limit != 0.5):
        p.error("Use --ternary for a zero limit greater than 0.5 and below 1")
    quantize(args)
