"""Run each freestanding C function, verifying the whole WebAssembly counterpart."""

import argparse
import ctypes as C
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json, sys, threading
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "python")]
from data import dataset, evaluate, NAMES
from swiftbox_mini import MULTIPLE, RASTERS, WORKSPACE, default_threshold

cv2.setNumThreads(1)
RELEASE = ROOT / "mini/release"
FIXED = {name: wh[0] for name, wh in RASTERS.items()}
FIXED.update({name + "-x64": FIXED[name] for name in ("pin", "seed")})


def height(name):
    return RASTERS.get(name.removesuffix("-x64"), (0, 320))[1]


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


def detector(name, library=None):
    f = C.CDLL(str(ROOT / "build/mini" / f"{library or name}.so")).d
    f.restype = None
    f.argtypes = (
        [C.c_void_p]
        + ([] if name in FIXED else [C.c_int, C.c_int])
        + [C.c_void_p]
        + ([C.c_void_p] if name in WORKSPACE else [])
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
        work = self.base + n + 20 * slots
        end = work + WORKSPACE.get(name, 0)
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
        self.invoke(
            self.store,
            self.base,
            *args,
            self.base + n,
            *([work] if name in WORKSPACE else []),
        )
        return np.frombuffer(
            C.string_at(ptr + self.base + n, 20 * slots), dtype="<f4"
        ).reshape(slots, 5)


def display_operating_point(name, photos, pred, split):
    """Score the fixed UI cut and all integer slider settings from the same ranks."""
    cut = default_threshold(name)
    point = evaluate(photos, pred, min_score=cut, verbose=False)
    result = dict(web_threshold=cut, web_point=point)
    if name in WORKSPACE:
        metric, traces = evaluate(photos, pred, details=True, verbose=False)
        scores = np.concatenate(traces)
        total = sum(metric["totals"])
        curve = []
        for step in range(5, 91):
            take = scores[:, 0] >= step / 100
            tp = int(scores[take, 1].sum())
            curve.append([step, tp, int(take.sum()) - tp])
        assert curve[round(cut * 100) - 5][1:] == [sum(point["tp"]), sum(point["fp"])]
        result["threshold_counts"] = curve
        if split == "dev":
            # F_beta = (1+beta^2) TP / (beta^2 GT + TP + FP).
            peak = max(curve, key=lambda x: x[1] / max(1, 0.64 * total + x[1] + x[2]))
            result["best_f08_threshold"] = peak[0] / 100
    return result


def run_one(name, photos, cfg):
    slots = 60 if name in MULTIPLE else 20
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
    joined = detector(name, "duomask") if name == "duo" else None
    bundled = (
        [
            ROOT / "mask/release" / ("duomask" + suffix + ".wasm")
            for suffix in ("", "-scalar")
        ]
        if joined
        else []
    )
    wasm_file = RELEASE / f"{name}.wasm"
    scalar_file = RELEASE / f"{name}-scalar.wasm"
    if not cfg.native_only:
        import wasmtime as wm

        engine = wm.Engine()
        module = wm.Module.from_file(engine, str(wasm_file))
        assert not module.imports
        assert sorted(e.name for e in module.exports) == ["d", "memory"]
        if name in WORKSPACE:
            scalar = wm.Module.from_file(engine, str(scalar_file))
            assert not scalar.imports
            assert sorted(e.name for e in scalar.exports) == ["d", "memory"]
        merged = [wm.Module.from_file(engine, str(file)) for file in bundled]
        for packed in merged:
            assert not packed.imports
            assert sorted(e.name for e in packed.exports) == ["d", "m", "memory"]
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
        elif name in WORKSPACE:
            if not hasattr(local, "work"):
                local.work = C.create_string_buffer(WORKSPACE[name])
            f(pix.ctypes.data, out.ctypes.data, local.work)
            if joined:
                native = np.empty_like(out)
                joined(pix.ctypes.data, native.ctypes.data, local.work)
                if not np.array_equal(native, out):
                    raise AssertionError((name, im.name, "combined C mismatch"))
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
            if name in WORKSPACE:
                if not hasattr(local, "scalar"):
                    local.scalar = Wasm(wm, engine, scalar)
                fallback = local.scalar.run(pix, fixed, slots, name)
                if err != 0 or not np.array_equal(out, fallback):
                    raise AssertionError((name, im.name, "C/SIMD/scalar mismatch"))
                if merged:
                    if not hasattr(local, "combined"):
                        local.combined = [Wasm(wm, engine, packed) for packed in merged]
                    for runtime in local.combined:
                        if not np.array_equal(
                            out, runtime.run(pix, fixed, slots, name)
                        ):
                            raise AssertionError(
                                (name, im.name, "combined Wasm mismatch")
                            )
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
    result.update(display_operating_point(name, photos, pred, cfg.split))
    if name in WORKSPACE:
        result["workspace_bytes"] = WORKSPACE[name]
        result["verified_scalar_wasm"] = not cfg.native_only
        result["size_scalar_wasm"] = scalar_file.stat().st_size
        result["scalar_wasm_sha256"] = hashlib.sha256(
            scalar_file.read_bytes()
        ).hexdigest()
    if joined:
        result["combined_sha256"] = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in [bundled[0].with_suffix(".c"), *bundled]
        }
        result["verified_combined_wasm"] = not cfg.native_only
    if name in WORKSPACE or name == "weave":
        result["source_sha256"] = hashlib.sha256(
            (RELEASE / f"{name}.c").read_bytes()
        ).hexdigest()
        result["wasm_sha256"] = hashlib.sha256(wasm_file.read_bytes()).hexdigest()
        result["ranking_iou75"] = evaluate(photos, pred, overlap=0.75, verbose=False)
        if cfg.prediction_dir or (cfg.predictions and name == "s10"):
            output = (
                cfg.prediction_dir / f"{name}-{cfg.split}.npz"
                if cfg.prediction_dir
                else cfg.predictions
            )
            if not str(output).endswith(".npz"):
                output = Path(str(output) + ".npz")
            np.savez_compressed(
                output,
                detections=np.concatenate(pred),
                counts=[len(b) for b in pred],
            )
            result["prediction_sha256"] = hashlib.sha256(
                output.read_bytes()
            ).hexdigest()
            if cfg.prediction_dir:
                metadata = dict(
                    **result,
                    preset="fixed",
                    model=name + ".c",
                    split=cfg.split,
                    threshold=cfg.threshold,
                    build_hash=result["wasm_sha256"],
                )
                output.with_suffix(".json").write_text(
                    json.dumps(metadata, indent=2) + "\n"
                )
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
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--predictions", type=Path, help="Save the S10 detections for automatic mask AP"
    )
    group.add_argument(
        "--prediction-dir",
        type=Path,
        help="Save Weave, Duo and S10 predictions with sidecars for audits",
    )
    args = p.parse_args()
    if args.prediction_dir:
        if args.native_only:
            p.error("--prediction-dir requires full C/Wasm verification")
        args.prediction_dir.mkdir(parents=True, exist_ok=True)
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
