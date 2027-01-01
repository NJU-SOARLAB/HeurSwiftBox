"""Evaluate the shipped C++ WebAssembly engine on decoded VOC photos, without a browser."""

import argparse, ctypes as C, json, sys, threading, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import wasmtime as wm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from data import NAMES, dataset, evaluate

cv2.setNumThreads(1)


class Runner:
    def __init__(self, engine, module, model, labels=NAMES):
        self.store = wm.Store(engine)
        self.api = wm.Instance(self.store, module, []).exports(self.store)
        self.mem = self.api["memory"]
        raw = np.frombuffer(model, np.uint8)
        self.copy(raw)
        assert self.api["sb_open"](self.store, len(model)) == 1
        self.output = self.api["sb_results"](self.store)
        assert self.output > 0
        self.classes = len(labels)
        assert [
            C.string_at(self.ptr() + self.api["sb_label"](self.store, c)).decode()
            for c in range(self.classes)
        ] == list(labels)
        assert not self.api["sb_label"](self.store, self.classes)

    def ptr(self):
        return C.cast(self.mem.data_ptr(self.store), C.c_void_p).value

    def copy(self, x):
        p = self.api["sb_buffer"](self.store, x.nbytes)
        assert 0 < p <= self.mem.data_len(self.store) - x.nbytes
        C.memmove(self.ptr() + p, x.ctypes.data, x.nbytes)

    def detect(self, rgba, mode):
        height, width = rgba.shape[:2]
        self.copy(rgba)
        n = self.api["sb_run"](
            self.store, width, height, mode, 0.0, (0.37, 0.37, 0.38, 0.45)[mode]
        )
        assert 0 <= n <= 160
        raw = np.frombuffer(
            C.string_at(self.ptr() + self.output, 24 * n), dtype="<f4"
        ).reshape(n, 6)
        out = raw[:, [0, 1, 2, 3, 5, 4]].copy()
        out[:, 4] = raw[:, 5].view("<i4")
        assert np.isfinite(out).all()
        assert np.all(out[:, 2:4] > out[:, :2]) and out.min(initial=0) >= -1.0e-3
        assert (
            np.all(out[:, 2:4] <= [width + 0.001, height + 0.001])
            and np.all(out[:, 4] < self.classes)
            and np.all(out[:, 5] <= 1)
        )
        shapes = []
        for i in range(24):
            dim = self.api["sb_dimensions"](self.store, i)
            if not dim:
                break
            shapes.append((dim >> 16, dim & 65535))
        assert len(shapes) == (1, 1, 3, 18)[mode] and min(map(min, shapes)) >= 320
        return out, shapes


def infer_wasm(records, cfg, labels=NAMES):
    model = cfg.model.read_bytes()
    engine = wm.Engine()
    module = wm.Module.from_file(engine, str(cfg.wasm))
    assert not module.imports
    local = threading.local()
    mode = ["fast", "balanced", "detail", "quality"].index(cfg.preset)

    def one(im):
        if not hasattr(local, "fn"):
            local.fn = Runner(engine, module, model, labels)
        rgba = cv2.cvtColor(im.pixels(), cv2.COLOR_BGR2RGBA)
        det, shapes = local.fn.detect(rgba, mode)
        return det, shapes, local.fn.mem.data_len(local.fn.store)

    digest = hashlib.sha256(model + cfg.wasm.read_bytes()).hexdigest()
    with ThreadPoolExecutor(cfg.jobs) as pool:
        before = time.monotonic()
        result = []
        for i in range(0, len(records), 500):
            batch = records[i : i + 500]
            f = None
            if cfg.cache:
                cfg.cache.mkdir(parents=True, exist_ok=True)
                f = cfg.cache / f"{digest}-{cfg.split}-{mode}-{i}-{len(batch)}.npz"
            if f and f.is_file():
                with np.load(f) as a:
                    pred = np.split(a["det"], np.cumsum(a["counts"])[:-1])
                    result.extend(zip(pred, a["dims"].tolist(), a["ram"].tolist()))
            else:
                rows = list(pool.map(one, batch))
                result.extend(rows)
                if f:
                    d, s, r = zip(*rows)
                    tmp = f.with_suffix(".partial.npz")
                    np.savez(
                        tmp,
                        det=np.concatenate(d),
                        counts=[len(a) for a in d],
                        dims=s,
                        ram=r,
                    )
                    tmp.replace(f)
            print(len(result), round(time.monotonic() - before, 2), flush=True)
    boxes, dims, ram = zip(*result)
    return boxes, dims, ram, digest


def run(cfg):
    records = dataset(cfg.split)[: cfg.limit]
    boxes, dims, ram, digest = infer_wasm(records, cfg)
    m, traces = evaluate(records, boxes, verbose=False, details=True)
    # Every threshold selects a prefix of the same ranked detections. Store
    # counts so the UI can show observed precision/recall without refitting.
    curve = []
    ranks = np.concatenate(traces)
    for step in range(5, 91):
        take = ranks[:, 0] >= step / 100
        hit = int(ranks[take, 1].sum())
        curve.append([step, hit, int(take.sum()) - hit])
    point = evaluate(records, boxes, min_score=cfg.threshold, verbose=False)
    print(
        "mAP07, mAP, P, R",
        np.round([m["map07"], m["map"], point["precision"], point["recall"]], 5),
    )
    native = [j for j, im in enumerate(records) if min(im.width, im.height) >= 320]
    rank = evaluate(
        [records[j] for j in native], [boxes[j] for j in native], verbose=False
    )
    info = dict(
        build_hash=digest,
        model=cfg.model.name,
        wasm=cfg.wasm.name,
        preset=cfg.preset,
        split=cfg.split,
        images=len(records),
        threshold=cfg.threshold,
        passes=sorted(set(map(len, dims))),
        min_processed_side=min(min(pair) for r in dims for pair in r),
        max_linear_memory_bytes=max(ram),
        ranking=m,
        ranking_iou75=evaluate(records, boxes, overlap=0.75, verbose=False),
        threshold_counts=curve,
        operating_point=point,
        at_040=evaluate(records, boxes, min_score=0.40, verbose=False),
        native_320=dict(images=len(native), ranking=rank),
    )
    if cfg.save:
        output = cfg.save.with_suffix(".npz")
        np.savez_compressed(
            output,
            detections=np.concatenate(boxes),
            counts=[len(b) for b in boxes],
        )
        info["prediction_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        cfg.save.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="dev")
    p.add_argument("--model", type=Path, default=ROOT / "models/swiftbox.sbx")
    p.add_argument("--wasm", type=Path, default=ROOT / "build/swiftbox.wasm")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--cache",
        type=Path,
        help="Optional local batches keyed by frozen model and module",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--preset", default="detail")
    p.add_argument("--threshold", type=float, default=0.40)
    p.add_argument("--save", type=Path)
    run(p.parse_args())
