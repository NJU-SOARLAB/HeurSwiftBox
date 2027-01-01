"""Run each freestanding C function, verifying the whole WebAssembly counterpart."""

import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import json, sys, threading
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import dataset, evaluate, NAMES

cv2.setNumThreads(1)
RELEASE = ROOT / "mini/release"
FIXED = {
    "c100": 512,
    "pin": 512,
    "pin-x64": 512,
    "c320": 568,
    "seed": 576,
    "seed-x64": 576,
    "fold": 576,
    "sweep": 576,
    "weave": 576,
    "grain": 576,
}


def height(name):
    return 512 if name in ("pin", "pin-x64") else 320


def pin_rows(raw):
    # Pin emits two 32-bit words per class on all three platforms.
    coords = raw.astype("<u4", copy=False).view("u1")[:, :4].astype("f") * 2
    return np.column_stack((coords, raw[:, 1].astype("f") / 1044480))


def c100_rows(raw):
    # Three-bit margins in sixteenths, relative to the four image edges.
    v = raw.astype("u4")
    return np.column_stack(
        (
            ((v >> 20) & 7) * 32,
            ((v >> 23) & 7) * 20,
            512 - ((v >> 26) & 7) * 32,
            320 - (v >> 29) * 20,
            (v & 1048575) / 1048575,
        )
    ).astype("f")


def detector(name):
    f = C.CDLL(str(ROOT / "build/mini" / f"{name}.so")).d
    f.restype = None
    f.argtypes = (
        [C.c_void_p] + ([] if name in FIXED else [C.c_int, C.c_int]) + [C.c_void_p]
    )
    return f


class Wasm:
    """Each worker has an isolated memory. Inputs follow the module's initial pages."""

    def __init__(self, wm, engine, module):
        self.store = wm.Store(engine)
        exports = wm.Instance(self.store, module, []).exports(self.store)
        self.invoke = exports["d"]
        self.memory = exports["memory"]
        self.base = self.memory.data_len(self.store)

    def run(self, rgba, fixed, slots, name):
        n = rgba.nbytes
        end = self.base + n + 20 * slots
        room = self.memory.data_len(self.store)
        if end > room:
            self.memory.grow(self.store, (end - room + 65535) // 65536)
        ptr = C.cast(self.memory.data_ptr(self.store), C.c_void_p).value
        C.memmove(ptr + self.base, rgba.ctypes.data, n)
        if name == "c100":
            C.memset(ptr + self.base + n, 0, 80)
            self.invoke(self.store, self.base + n, self.base)
            return np.frombuffer(C.string_at(ptr + self.base + n, 80), dtype="<u4")
        if name == "pin":
            self.invoke(self.store, self.base + n, self.base)
            return np.frombuffer(
                C.string_at(ptr + self.base + n, 160), dtype="<u4"
            ).reshape(20, 2)
        args = [] if fixed else [rgba.shape[1], rgba.shape[0]]
        self.invoke(self.store, self.base, *args, self.base + n)
        return np.frombuffer(
            C.string_at(ptr + self.base + n, 20 * slots), dtype="<f4"
        ).reshape(slots, 5)


def run_one(name, photos, cfg):
    slots = 60 if name in ("sweep", "weave") else 20
    fixed = name in FIXED
    asm = (
        detector(name + "-x64")
        if cfg.assembly
        and (
            name == "seed"
            or (name == "pin" and "bmi2" in Path("/proc/cpuinfo").read_text().split())
        )
        else None
    )
    f = detector(name)
    wasm_file = RELEASE / f"{name}.wasm"
    if not cfg.native_only:
        import wasmtime as wm

        engine = wm.Engine()
        module = wm.Module.from_file(engine, str(wasm_file))
        assert not module.imports
        assert sorted(e.name for e in module.exports) == ["d", "memory"]
    local = threading.local()

    def infer(im):
        pix = cv2.cvtColor(im.pixels(), cv2.COLOR_BGR2RGBA)
        if fixed:
            pix = cv2.resize(
                pix, (FIXED[name], height(name)), interpolation=cv2.INTER_AREA
            )
        h, w = pix.shape[:2]
        assert max(w, h) <= 4096
        out = np.empty((slots, 5), np.float32)
        args = [] if fixed else [w, h]
        if name == "c100":
            words = np.zeros(20, "u4")
            f(words.ctypes.data, pix.ctypes.data)
            out = c100_rows(words)
        elif name == "pin":
            words = np.empty((20, 2), "u4")
            f(words.ctypes.data, pix.ctypes.data)
            out = pin_rows(words)
        else:
            f(pix.ctypes.data, *args, out.ctypes.data)
        if asm:
            if name == "pin":
                raw = np.empty((20, 2), "<u4")
                asm(raw.ctypes.data, pix.ctypes.data)
                assert np.array_equal(words, raw)
                check = pin_rows(raw)
            else:
                check = np.empty_like(out)
                asm(pix.ctypes.data, check.ctypes.data)
            if not np.array_equal(out, check):
                raise AssertionError((name, im.name, "x64 mismatch"))
        err = 0.0
        if not cfg.native_only:
            if not hasattr(local, "wasm"):
                local.wasm = Wasm(wm, engine, module)
            other = local.wasm.run(pix, fixed, slots, name)
            if name in ("c100", "pin"):
                assert np.array_equal(words, other)
                other = c100_rows(other) if name == "c100" else pin_rows(other)
            err = float(np.max(np.abs(out - other)))
            if err > 1.0e-4 or not np.isfinite(err):
                raise AssertionError((name, im.name, err))
            out = other.copy()
        assert (
            np.isfinite(out).all()
            and out[:, :4].min() >= 0
            and out[:, 4].min() >= 0
            and out[:, 4].max() <= 1
        )
        assert np.all(out[:, 2:4] > out[:, :2])
        assert out[:, 2].max() <= w + 0.001 and out[:, 3].max() <= h + 0.001
        # Scores have already been computed by the module. Reproject the
        # fixed input's pixel units to the dimensions of the original label.
        if fixed:
            out[:, :4] *= np.asarray(
                [im.width / w, im.height / h] * 2, dtype=np.float32
            )
        pred = np.column_stack(
            (out[:, :4], np.arange(slots, dtype="f") % 20, out[:, 4])
        )
        return pred[pred[:, 5] > 0], err

    with ThreadPoolExecutor(cfg.jobs) as pool:
        pred, errs = zip(*pool.map(infer, photos))

    def report(ims, boxes):
        return dict(
            images=len(ims),
            ranking=evaluate(ims, boxes, verbose=False),
            operating_point=evaluate(
                ims, boxes, min_score=cfg.threshold, verbose=False
            ),
        )

    result = report(photos, pred)
    result["max_per_class"] = slots // 20
    chosen = [i for i, im in enumerate(photos) if min(im.width, im.height) >= 320]
    result["native_320"] = report(
        [photos[i] for i in chosen], [pred[i] for i in chosen]
    )
    result.update(
        size_c=(RELEASE / f"{name}.c").stat().st_size,
        size_wasm=wasm_file.stat().st_size,
        input=f"{FIXED[name]}x{height(name)} RGBA"
        if fixed
        else "RGBA, native dimensions, minimum working raster 320x320",
        verified_wasm=not cfg.native_only,
        max_absolute_error=max(errs) if not cfg.native_only else None,
    )
    if asm:
        result["verified_x64"] = True
        result["size_x64"] = (ROOT / f"build/mini/{name}-x64.bin").stat().st_size
    result["web_threshold"] = 0.60 if name in ("pin", "seed", "byte", "c320") else 0.28
    if name == "c100":
        result["web_threshold"] = 0.90
    result["web_point"] = evaluate(
        photos, pred, min_score=result["web_threshold"], verbose=False
    )
    m = result["ranking"]
    p = result["operating_point"]
    print(
        f"{name} C={result['size_c']} WASM={result['size_wasm']} AP07={m['map07'] * 100:.3f} AP={m['map'] * 100:.3f} P={p['precision'] * 100:.2f} R={p['recall'] * 100:.2f} delta={max(errs):.2g}",
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument(
        "--assembly",
        action="store_true",
        help="compare optional native Seed and Pin builds on Linux x86-64 (Pin requires BMI2)",
    )
    names = sorted(p.stem for p in RELEASE.glob("*.c"))
    p.add_argument("--models", nargs="+", choices=names, default=names)
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int)
    p.add_argument("--threshold", type=float, default=0.28)
    p.add_argument("--native-only", action="store_true")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    photos = dataset(args.split)[: args.limit]
    results = dict(
        split=args.split,
        n=len(photos),
        classes=NAMES,
        threshold=args.threshold,
        models={},
    )
    for name in args.models:
        results["models"][name] = run_one(name, photos, args)
        if args.save:
            args.save.write_text(json.dumps(results, indent=2) + "\n")
