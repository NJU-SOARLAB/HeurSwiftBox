"""Rebuild the two three-instance compact C detectors from their raw VOC training set."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess, ctypes as C, sys, time
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import emit as mod
from rounding import quantize
from data import WORK, dataset, iou
import margin

cv2.setNumThreads(1)


def prepare_native():
    for name in ("cells", "windows"):
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fno-math-errno",
                "-ffp-contract=off",
                "-march=native",
                "-fPIC",
                "-shared",
                str(HERE / (name + ".c")),
                "-o",
                str(WORK / (name + ".so")),
            ],
            check=True,
        )
    f = C.CDLL(str(WORK / "windows.so")).windows
    f.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p] + [C.c_int] * 4
    f.restype = None
    return f


def prepare(ds):
    records = dataset(ds)
    cells = C.CDLL(str(WORK / "cells.so")).cells
    cells.restype = None
    cells.argtypes = [C.c_void_p, C.c_void_p]
    q = np.lib.format.open_memmap(
        WORK / (ds + "-tiles.npy"),
        mode="w+",
        dtype="f",
        shape=(len(records), 32, 32, 10),
    )

    def one(index):
        pix = cv2.cvtColor(
            cv2.resize(
                records[index].pixels(), (576, 320), interpolation=cv2.INTER_AREA
            ),
            cv2.COLOR_BGR2RGBA,
        )
        q[index].fill(0)
        cells(pix.ctypes.data, q[index].ctypes.data)

    now = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(len(q))))
    q.flush()
    print(ds, len(q), round(time.monotonic() - now, 1), flush=True)


@lru_cache(None)
def images(ds):
    return dataset(ds)


@lru_cache(None)
def cells(ds):
    return np.load(WORK / (ds + "-tiles.npy"), mmap_mode="r")


@lru_cache(None)
def truth(ds):
    gt = []
    for im in images(ds):
        g = im.gt[im.gt[:, 5] == 0].copy()
        g[:, :4] *= [32 / im.width, 32 / im.height] * 2
        gt.append(g)
    return gt


def setup(patch=6, field=10, stride=2, extra=1, inner=4, step=1, minimum=2, maximum=7):
    rg = range(minimum, maximum + 1)

    def centers(a):
        return [
            16 + b * a * step
            for b in range(-8, 9)
            if inner * a // 2 - 1 <= 16 + b * a * step <= 33 - inner * a // 2
        ]

    picks = [
        [x, y, a, b] for a in rg for b in rg for x in centers(a) for y in centers(b)
    ]
    shape = np.array(picks, "i")
    cx = shape[:, :2]
    delta = shape[:, 2:] * inner / 2
    boxes = np.column_stack((cx - delta, cx + delta)).clip(0, 32).astype("f")
    return NS(
        shape=shape,
        anchors=boxes,
        d=patch * patch // 2 * field * stride + 12 * extra,
        patch=patch,
        field=field,
        stride=stride,
        extra=extra,
        inner=inner,
    )


def features(cfg, idx, ds, ix=None):
    boxes = cfg.shape if ix is None else cfg.shape[ix]
    f = np.empty((len(boxes), cfg.d), "f")
    windows(
        cells(ds)[idx].ctypes.data,
        boxes.ctypes.data,
        len(boxes),
        f.ctypes.data,
        cfg.patch,
        cfg.field,
        cfg.stride,
        cfg.extra,
    )
    return f


def windows_fit(cfg, tag, ds="fit", neg=46, pos=6, jobs=7):
    samples = images(ds)
    gt = truth(ds)
    cells(ds)
    dim = cfg.d
    areas = (cfg.anchors[:, 2:4] - cfg.anchors[:, :2]).prod(1)
    prob = areas**0.66
    prob /= prob.sum()

    def one(idx):
        g = gt[idx]
        ol = iou(cfg.anchors, g)
        m = ol.max(1, initial=0)
        lab = g[ol.argmax(1), 4] if len(g) else np.full(len(m), -1)
        best = ol.max(0, initial=0)
        rg = np.random.default_rng(idx)
        selections = [rg.choice(len(areas), neg, replace=False, p=prob)]
        for j in range(len(g)):
            order = np.argsort(-ol[:, j])
            selections.append(order[:pos])
        chosen = np.unique(np.concatenate(selections))
        fx = features(cfg, idx, ds, chosen)
        return (
            fx.astype("e"),
            np.column_stack([cfg.anchors[chosen], lab[chosen], m[chosen]]).astype("f"),
            (best > 0.5).sum(),
            len(g),
        )

    before = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(one, range(len(samples))))
    x = np.concatenate([r[0] for r in rows])
    t = np.concatenate([r[1] for r in rows])
    hit = sum(r[2] for r in rows) / sum(r[3] for r in rows)
    print(
        "cache",
        tag,
        len(samples),
        len(areas),
        x.shape,
        "coverage",
        round(hit, 4),
        "elapsed",
        round(time.monotonic() - before, 2),
        flush=True,
    )
    np.savez(WORK / (tag + ".npz"), x=x, t=t)
    return x, t


def encode(x, radix):
    # Printable rANS stream. Reserve one unit for each sign. The zeros
    # occupy 3/5 of the coding range in Sweep and 4/6 in Weave.
    assert radix in (5, 6)
    lower = 1000000 if radix == 5 else 600000
    trits = x[::-1].tolist()
    assert set(trits) == {-1, 0, 1}

    def build(start):
        state = lower + start
        out = []
        for c in trits:
            f = 1 if c else radix - 2
            while state >= lower // radix * 92 * f:
                state, v = divmod(state, 92)
                out.append(v + 35)
            state, j = divmod(state, f)
            state = state * radix + j + (2 if not c else int(c > 0))
        while state:
            state, v = divmod(state, 92)
            out.append(v + 35)
        return bytes(reversed(out))

    # The emitted length includes C escapes. Vary the legal final state
    # to avoid expensive escapes without changing any classifier weight.
    def cost(raw):
        return len(raw) + raw.count(b"\\") + raw.count(b"??")

    blob = min((build(j * 839) for j in range(500)), key=cost)
    pos = k = 0
    for c in x:
        while k < lower:
            k = k * 92 + blob[pos] - 35
            pos += 1
        l = k % radix
        k = k // radix if l < 2 else k // radix * (radix - 2) + l - 2
        assert c == (l * 2 - 1 if l < 2 else 0)
    assert pos == len(blob)
    return blob


def export(cfg, model, packed, shifts):
    b = model["bias"] + 4050
    header = np.r_[model["unit"], b // 90, b % 90, shifts]
    assert len(header) == 102 and header.min() >= 0 and header.max() < 90
    data = mod.literal(bytes(np.asarray(header + 35, "u1")) + packed).replace(
        "??", "?\\?"
    )
    # Relative first/second/third peak, shape and vertical position,
    # corrected by the within-image mean and variance of class peaks.
    small = cfg.patch == 4
    n = cfg.d
    # Keep the grid centered at 16 for every box shape. The 4x4 patch
    # fits exactly. Weave adds an outer ring that needs edge clamping.
    count = (
        sum(
            len(range(2 * a + step * (a - 5), 33 - 2 * a, 2 + step))
            for a in range(2, 8)
            for step in [0 if small else a // 6]
        )
        ** 2
    )
    assert count == (2304 if small else 1936)
    fields = dict(
        D=n,
        COUNT=count,
        CLAMP="" if small else "int P(int i){return H(0,L(31,i));}",
        REGION="u=p+a;v=q+b;R=1.f/(a*b);"
        if small
        else "u=P(p+a-1)+1;v=P(q+b-1)+1;p=P(p);q=P(q);R=1.f/((u-p)*(v-q));",
        X0="" if small else "+a/6*(a-5)",
        Y0="" if small else "+b/6*(b-5)",
        DX="" if small else "+a/6",
        DY="" if small else "+b/6",
        SUPPORT="R+=.03f*__builtin_sqrtf(V);" if small else "R-=.3f/V;",
        RADIX=5 if small else 6,
        ZERO=3 if small else 4,
        LOW="1e6" if small else "6e5",
        N=20 * n,
        MAIN=n - 12,
        SHIFT=n - 42,
        HALF=cfg.patch // 2,
        R=round((0.082 if small else 0.095) * 20 * 8192),
        GAIN=".52f" if small else ".6f",
        CEN=".225f" if small else ".175f",
        DATA=data,
    )
    s = (HERE / "multi.c.in").read_text()
    for k, v in fields.items():
        s = s.replace("@" + k + "@", str(v))
    return mod.minify(s)


def cut(key, program):
    # Read raw, pre-threshold scores from the very C function that ships.
    out = WORK / (key + "-cal.so")
    src = program.replace("o[4]=(1+t/(.2f+__builtin_fabsf(t)))/2;", "o[4]=t;")
    assert src != program
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-fno-math-errno",
            "-shared",
            "-fPIC",
            "-xc",
            "-",
            "-o",
            str(out),
        ],
        input=src.encode(),
        check=True,
    )
    f = C.CDLL(str(out)).d
    f.argtypes = [C.c_void_p, C.c_void_p]
    f.restype = None
    ims = images("07train")

    def one(im):
        img = cv2.cvtColor(
            cv2.resize(im.pixels(), (576, 320), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGBA,
        )
        a = np.empty((3, 20, 5), "f")
        f(img.ctypes.data, a.ctypes.data)
        return a[:, :, 4].max(0)

    with ThreadPoolExecutor(7) as pool:
        scores = np.stack(list(pool.map(one, ims)))
    present = np.array(
        [np.bincount(im.gt[:, 4].astype(int), minlength=20) > 0 for im in ims]
    )
    rates = np.clip(0.55 * present.mean(0), 0.004, 0.24)
    cuts = [np.quantile(z, 1 - r) for z, r in zip(scores.T, rates)]
    return np.rint((np.array(cuts) + 0.16) * 32).astype(int) + 20


def mine(cfg, model, jobs=9):
    """Take false alarms and a range of foreground scores from the fit split."""
    gt = truth("fit")
    cells("fit")
    mat, bias = model["W"], model["b"]
    distance = np.abs(cfg.shape[:, :2] / 16 - 1).sum(1)
    prior = (0.6 * (cfg.shape[:, 2:].sum(1) / 16 - 0.175 * distance)).astype("f")

    def one(idx):
        x = features(cfg, idx, "fit")
        g = gt[idx]
        overlap = iou(cfg.anchors, g)
        scores = x @ mat + bias
        scores = (
            scores / (0.095 + np.abs(scores).mean(1, keepdims=True)) + prior[:, None]
        )
        best = overlap.max(1, initial=0)
        bg = np.flatnonzero(best < 0.43)
        # Include both overall maxima and a representative per class.
        peak = scores.max(1)
        chosen = bg[np.argsort(-peak[bg])[:16]].tolist()
        if len(bg):
            chosen.extend(bg[scores[bg].argmax(0)])
        label = g[overlap.argmax(1), 4] if len(g) else np.full(len(overlap), -1)
        for j, box in enumerate(g):
            ids = np.flatnonzero(overlap[:, j] > 0.55)
            if len(ids):
                v = scores[ids, int(box[4])]
                chosen.extend(ids[np.argsort(v)[:4]])
                chosen.extend(ids[np.argsort(-v)[:4]])
        pick = np.unique(np.asarray(chosen, "i"))
        target = np.column_stack((cfg.anchors[pick], label[pick], best[pick]))
        return x[pick].astype("e"), target.astype("f")

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(one, range(len(gt))))
    return tuple(np.concatenate(group) for group in zip(*rows))


def fit(key, patch):
    cfg = setup(patch=patch, stride=3)
    x, t = windows_fit(cfg, key, neg=48, pos=7)
    # Train masks, margin fitting, and per-channel discrete projection.
    if patch == 4:
        low, ignore, bg, power, lam, rounds = 0.6, 0.4, 0.9, 0.35, 0.015, 85
    else:
        low, ignore, bg, power, lam, rounds = 0.59, 0.43, 0.64, 0.48, 0.055, 53
    options = NS(
        root=1.0,
        geom=1.0,
        lam=lam,
        rounds=[rounds],
        low=low,
        ignore=ignore,
        bg=bg,
        power=power,
        scale_weight=0.0,
    )
    y, w = margin.output(t, options)
    for _, (mat, bias) in margin.fit(x, y, w, options):
        pass
    period = cfg.field * cfg.stride
    g = np.r_[np.arange(cfg.d - 12) % period, period + np.arange(12)]
    reg, steps, gain = (0.085, 14, 1.0) if patch == 4 else (0.14, 21, 1.2)
    model = quantize(mat, bias, x[::17].astype("f"), g, 3, reg, steps, 8192, gain)
    if patch == 6:
        # Mine with the discrete first pass so that rounding errors also
        # influence which backgrounds the second template has to reject.
        n = len(x)
        extra, labels = mine(cfg, model)
        print("mined", len(extra), "windows", flush=True)
        x = np.concatenate((x, extra))
        t = np.concatenate((t, labels))
        del extra, labels
        options.ignore, options.bg, options.lam = 0.42, 0.70, 0.04
        options.rounds = [55]
        y, w = margin.output(t, options)
        w[n:] *= 0.8
        for _, (mat, bias) in margin.fit(x, y, w, options):
            pass
        model = quantize(mat, bias, x[::17].astype("f"), g, 3, reg, steps, 8192, gain)
    del x, t
    # The operating point uses the training partition only.
    path = WORK / (key + ".c")
    coeff = encode(model["coeff"].T.ravel(), 5 if patch == 4 else 6)
    calibrate = export(cfg, model, coeff, np.full(20, 20))
    shifts = cut(key, calibrate)
    program = export(cfg, model, coeff, shifts)
    path.write_bytes(program.encode("ascii"))
    print("saved", key, len(program), "bytes", flush=True)


if __name__ == "__main__":
    windows = prepare_native()
    if not (WORK / "fit-tiles.npy").is_file():
        prepare("fit")
    fit("sweep", 4)
    fit("weave", 6)
