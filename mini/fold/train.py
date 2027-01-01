"""Fit horizontally symmetric edge templates and a size prior per class."""

import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import subprocess, sys
from types import SimpleNamespace as NS
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from emit import literal, minify
from rounding import quantize
from data import dataset, WORK
import margin


def prepare():
    target = WORK / "fit8x3.npy"
    if target.exists():
        return
    cv2.setNumThreads(1)
    so = WORK / "centres.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            str(HERE / "cues.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    f = C.CDLL(str(so)).cues
    f.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int]
    f.restype = None

    def one(im):
        img = cv2.cvtColor(
            cv2.resize(im.pixels(), (576, 320), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGBA,
        )
        z = np.zeros((8, 8, 12), "f")
        f(img.ctypes.data, z.ctypes.data, 8, 3)
        return z

    with ThreadPoolExecutor(8) as pool:
        np.save(target, np.stack(list(pool.map(one, images("fit")))))


@lru_cache(None)
def images(split):
    return dataset(split)


@lru_cache(None)
def truth(split):
    g = np.concatenate(
        [
            im.gt / [im.width, im.height, im.width, im.height, 1, 1]
            for im in images(split)
        ]
    ).astype("f")
    idx = np.repeat(np.arange(len(images(split))), [len(im.gt) for im in images(split)])
    return idx[g[:, 5] == 0], g[g[:, 5] == 0]


@lru_cache(None)
def shapes(bins=8):
    idx, gt = truth("fit")
    sizes = []
    for c in range(20):
        g = gt[gt[:, 4] == c]
        bw = (g[:, 2] - g[:, 0])[:, None]
        bh = (g[:, 3] - g[:, 1])[:, None]
        wh = np.mgrid[2 : bins + 1, 2 : bins + 1].reshape(2, -1).T / float(bins)
        w, h = wh.T
        a = np.minimum(bw, w) * np.minimum(bh, h)
        ov = a / (bw * bh + w * h - a)
        utility = np.sum((ov - 0.44).clip(0, 0.34) * (bw * bh) ** 0.28, axis=0)
        sizes.append(wh[np.argmax(utility)])
    return np.array(sizes, "f")


def boxes(n, k, step=1):
    span = np.arange(0, n - k + 1, step) + k * 0.5
    p = np.array([[x, y] for y in span for x in span], "f") / n
    centers = p[:, None, :]
    delta = shapes()[None] / 2
    return np.concatenate([centers - delta, centers + delta], axis=2).clip(0, 1)


@lru_cache(None)
def targets(n, k, step, form=0):
    idx, g = truth("fit")
    classes = g[:, 4].astype("i")
    r = boxes(n, k, step)
    loc = r[:, classes, :].transpose(1, 0, 2)
    a = np.maximum(loc[:, :, :2], g[:, None, :2])
    b = np.minimum(loc[:, :, 2:], g[:, None, 2:4])
    inter = (b - a).clip(min=0).prod(2)
    u = (loc[:, :, 2:] - loc[:, :, :2]).prod(2) + (
        g[:, None, 2:4] - g[:, None, :2]
    ).prod(2)
    ov = inter / (u - inter)
    y = np.zeros((len(images("fit")), len(r), 20), "f")
    if form == 0:
        v = ((ov - 0.30) * 3.5).clip(0, 1)
    if form == 1:
        v = (ov > 0.47).astype("f")
    if form == 2:
        v = ((ov - 0.15) * 1.95).clip(0, 1)
    if form == 3:
        xy = (
            (g[:, None, :2] + g[:, None, 2:4]) - (loc[:, :, :2] + loc[:, :, 2:4])
        ) * 0.5
        v = (ov**0.5) * np.exp(-6 * (xy**2).sum(2) * n)
    np.maximum.at(y, (idx, slice(None), classes), v)
    return y


def feat(split, n, stride, k, step, channels, norm, fold):
    z = np.load(WORK / f"{split}{n}x{stride}.npy")
    area = 576 * 320 / n**2
    z /= area
    z[:, :, :, 6:9] /= 150.0
    if norm > 0:
        for c in [0, 1, 2, 3, 4, 5, 10, 11]:
            z[:, :, :, c] /= z[:, :, :, 9] + norm
        z[:, :, :, 9] /= z[:, :, :, 9] + norm
    else:
        z[:, :, :, :6] /= 40
    fields = []
    for c in channels:
        q = int(c, 16)
        p = z[:, :, :, q]
        if q in [2, 3] and fold:
            if q == 3:
                p = z[:, :, :, 2] - p
            else:
                p = p + z[:, :, :, 3]
        fields.append(p)
    t = np.stack(fields, axis=3)
    x = np.lib.stride_tricks.sliding_window_view(t, (k, k), axis=(1, 2))[
        :, ::step, ::step
    ].transpose(0, 1, 2, 4, 5, 3)
    if fold:
        signs = [-1 if c in "34" else 1 for c in channels]
        x = x[:, :, :, :, : k // 2] + x[:, :, :, :, ::-1][
            :, :, :, :, : k // 2
        ] * np.array(signs, dtype=np.float32)
    return np.ascontiguousarray(x).reshape(
        (len(x), -1, k * (k // 2 if fold else k) * len(channels))
    )


def fit(
    n,
    stride,
    k,
    step,
    channels,
    norm=24.0,
    fold=True,
    form=0,
    lam=0.1,
    bg=0.34,
    power=0.4,
    rounds=35,
):
    fg = feat("fit", n, stride, k, step, channels, norm, fold)
    target = targets(n, k, step, form).reshape(-1, 20)
    x = fg.reshape(-1, fg.shape[2])
    total = target.sum(0)
    factors = (total.mean() / total) ** power
    w = bg + (target * factors).max(1)
    cfg = NS(root=1.0, geom=1.0, lam=lam, rounds=[rounds])
    for _, (coef, inter) in margin.fit(x, target, w, cfg):
        pass
    return (coef, inter), x


def shape_table(y, split="fit", penalty=30, n=8):
    idx, g = truth(split)
    cls = g[:, 4].astype(int)
    gt = g[:, 0:4]
    ids = y.argmax(1)
    peaks = y.max(1)
    # best AP estimates for all shapes with shrinkage
    centres = np.array(
        [[(3 + x) / 8, (3 + y) / 8] for y in range(3) for x in range(3)], "f"
    )
    dims = np.mgrid[2 : n + 1, 2 : n + 1].reshape(2, -1).T.astype("f") / n
    d = centres[ids[idx, cls], None, :]
    a = np.clip(d - dims / 2, 0, 1)
    b = np.clip(d + dims / 2, 0, 1)
    v = (
        (np.minimum(b, gt[:, None, 2:]) - np.maximum(a, gt[:, None, :2]))
        .clip(min=0)
        .prod(2)
    )
    iou = v / ((b - a).prod(2) + (gt[:, 2:] - gt[:, :2]).prod(1)[:, None] - v)
    selected = []
    for c in range(20):
        mask = cls == c
        order = np.argsort(-peaks[:, c], kind="stable")
        hit = np.zeros((len(y), len(dims)), "f")
        np.maximum.at(hit, idx[mask], np.clip((iou[mask] - 0.44) / 0.12, 0, 1))
        hit = hit[order]
        p = np.cumsum(hit, 0) / (penalty + np.arange(1, len(hit) + 1))[:, None]
        aps = (p * hit).sum(0)
        selected.append(dims[aps.argmax()])
    return np.asarray(selected, "f")


def score(s, smooth=0.025, prior=0.13, context=0.0, l2=1.0, cs=0, contrast=0.0):
    var = np.mean(abs(s) ** l2, 2, keepdims=True) ** (1 / l2)
    r = s / (smooth + var)
    r -= contrast * r.mean(2, keepdims=True)
    r += prior * np.array([-1, 0, -1, 0, 1, 0, -1, 0, -1], "f")[None, :, None]
    return r


def emit(model, l, cut, dim, off=0.025, boost=0.13, den=16384):
    u = model["unit"]
    w = model["coeff"].T.ravel() + l // 2
    n = {3: 4, 4: 3, 9: 2}[l]
    code = w.reshape(-1, n) @ l ** np.arange(n)
    b = model["bias"] + 4050
    dims = np.rint(dim * 8).astype(int) - 1
    table = np.r_[u, b // 90, b % 90, dims[:, 0] + 8 * dims[:, 1], cut, code]
    assert table.min() >= 0 and table.max() < 90
    text = literal(bytes(np.asarray(table + 35, "u1"))).replace("??", "?\\?")
    src = (HERE / "fold.c.in").read_text()
    for tag, value in [
        ("DATA", text),
        ("COLS", n),
        ("BASE", l),
        ("MID", l // 2),
        ("SMOOTH", round(off * 20 * den)),
        ("PRI", str(boost)[1:] + "f"),
    ]:
        src = src.replace("@" + tag + "@", str(value))
    return minify(src)


def thresholds(y):
    classes = np.array(
        [np.bincount(im.gt[:, 4].astype(int), minlength=20) > 0 for im in images("fit")]
    )
    q = np.clip(classes.mean(0) * 0.60, 0.005, 0.22)
    scores = np.asarray([np.quantile(s, 1 - v) for s, v in zip(y.max(1).T, q)])
    return np.rint(24 * (scores + 0.21)).astype(int).clip(0, 89)


def grain(raw, x, off=0.065, prior=0.0):
    model = quantize(*raw, x, np.zeros(36, int), 3, reg=0.1)
    norm = model["unit"][0] ** 2 / 16384
    model["b"] = np.clip(np.rint(model["b"] * 16 / norm), -45, 44) * norm / 16
    yy = score(x.reshape(-1, 9, 36) @ model["W"] + model["b"], off, prior)
    dim = shape_table(yy)
    codes = (model["coeff"].T.ravel() + 1).reshape(-1, 4) @ 3 ** np.arange(4)
    sizes = np.rint(dim * 8).astype(int) - 1
    table = np.r_[
        np.rint(model["b"] / norm * 16) + 45,
        sizes[:, 0] + sizes[:, 1] * 8,
        thresholds(yy),
        codes,
    ]
    assert 0 <= table.min() and table.max() < 90
    data = literal(bytes(np.asarray(table + 35, "u1"))).replace("??", "?\\?")
    s = minify(
        (HERE / "grain.c.in")
        .read_text()
        .replace("@DATA@", data)
        .replace("@OFFSET@", str(round(off * 20 / norm)))
        .replace("@BIAS@", str(prior)[1:] + "f")
    )
    return s


if __name__ == "__main__":
    prepare()

    def train(channels):
        return fit(8, 3, 6, 1, channels, 32, True, 3, 0.06, 0.18, 0.48)

    (WORK / "grain.c").write_bytes(grain(*train("ab")).encode())
    raw, x = train("01236789")
    m = quantize(*raw, x, np.arange(144) % 8, 3)
    y = score(x.reshape(-1, 9, 144) @ m["W"] + m["b"], 0.025, 0.14)
    s = emit(m, 3, thresholds(y), shape_table(y), 0.025, 0.14)
    (WORK / "fold.c").write_bytes(s.encode())
