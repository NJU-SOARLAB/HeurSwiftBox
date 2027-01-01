"""Evaluate all 80 COCO categories or the 20 categories shared with VOC."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
os.environ["SB_COCO"] = "1"
from coco_data import COCO_IDS, COCO_NAMES, DATA
from data import VOC_NAMES, dataset
from eval_voc import detect
from extra import aliases
from swiftbox import Detector


def compact_predictions(images, cfg):
    """Evaluate a self-contained three-slot detector on its native raster."""
    import cv2
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import wasmtime as wm

    sys.path.insert(0, str(ROOT / "mini"))
    from test_c import Wasm
    from swiftbox_mini import RASTERS

    name = cfg.compact
    width, height = RASTERS[name]

    local = threading.local()
    engine = wm.Engine()
    module = wm.Module.from_file(engine, str(cfg.wasm))
    assert not module.imports
    digest = hashlib.sha256(cfg.wasm.read_bytes()).hexdigest()
    labels = np.arange(60, dtype="f") % 20

    def one(im):
        if not hasattr(local, "net"):
            local.net = Wasm(wm, engine, module)
        rgba = cv2.cvtColor(im.pixels(), cv2.COLOR_BGR2RGBA)
        pixels = cv2.resize(rgba, (width, height), interpolation=cv2.INTER_AREA)
        net = local.net
        out = net.run(pixels, True, 60, name)
        assert np.isfinite(out).all() and np.all(out[:, 2:4] > out[:, :2])
        boxes = np.column_stack([out[:, :4], labels, out[:, 4]])
        boxes[:, :4] *= [im.width / width, im.height / height] * 2
        return boxes[np.argsort(-boxes[:, 5], kind="stable")], net.memory.data_len(
            net.store
        )

    boxes, ram = [], []
    if cfg.cache:
        cfg.cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(cfg.jobs) as pool:
        for i in range(0, len(images), 500):
            batch = images[i : i + 500]
            file = (
                cfg.cache / f"{name}-{digest}-coval-{i}-{len(batch)}.npz"
                if cfg.cache
                else None
            )
            if file and file.is_file():
                with np.load(file, allow_pickle=False) as data:
                    pred, memory = data["boxes"], data["ram"]
            else:
                pred, memory = zip(*pool.map(one, batch))
                if file:
                    temp = file.with_suffix(".partial.npz")
                    np.savez(temp, boxes=pred, ram=memory)
                    temp.replace(file)
            boxes.extend(pred)
            ram.extend(memory)
            print(name, len(boxes), "images", flush=True)
    return boxes, [[(width, height)]] * len(images), ram, digest


def main(cfg):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if cfg.compact:
        cfg.wasm = (
            ROOT / "mask/release/duomask.wasm"
            if cfg.compact == "duo"
            else ROOT / f"mini/release/{cfg.compact}.wasm"
        )
        cfg.model = cfg.wasm.with_suffix(".c")
        cfg.shared = True
        cfg.preset = "fixed"
    if cfg.mask_report and not cfg.wasm:
        raise ValueError("the automatic mask benchmark requires a Wasm detector")
    t = time.monotonic()
    images = dataset("coval")
    assert len(images) == 5000
    if cfg.compact:
        labels = VOC_NAMES
    elif cfg.wasm:
        with cfg.model.open("rb") as stream:
            code = int.from_bytes(stream.read(16)[12:16], "little")
        labels = {1: VOC_NAMES, 80: COCO_NAMES}[code]
    else:
        with Detector(cfg.model, cfg.preset, 0.0, library=cfg.lib) as detector:
            labels = list(detector.names)
    shared = {aliases.get(v, v) for v in VOC_NAMES}
    if labels == VOC_NAMES and not cfg.shared:
        raise ValueError("The 20-class model requires --shared")
    if labels not in (VOC_NAMES, COCO_NAMES):
        raise ValueError("Unexpected class order")
    category_ids = [COCO_IDS[COCO_NAMES.index(aliases.get(k, k))] for k in labels]
    wanted = [
        key
        for name, key in zip(COCO_NAMES, COCO_IDS)
        if not cfg.shared or name in shared
    ]
    assert len(wanted) == (20 if cfg.shared else 80)
    if cfg.compact:
        raw, dims, ram, digest = compact_predictions(images, cfg)
    elif cfg.wasm:
        from eval_wasm import infer_wasm

        raw, dims, ram, digest = infer_wasm(images, cfg, labels)
    else:
        raw, _ = detect(images, cfg)
    print(
        "finished",
        len(raw),
        "images in",
        round(time.monotonic() - t, 2),
        "s",
        flush=True,
    )
    rows = []
    for im, boxes in zip(images, raw):
        # Retain the application's global cap before filtering categories.
        for x, y, X, Y, c, s in boxes[:100]:
            category = category_ids[int(c)]
            if category not in wanted:
                continue
            rows.append(
                dict(
                    image_id=int(im.name),
                    category_id=category,
                    bbox=[float(x), float(y), float(X - x), float(Y - y)],
                    score=float(s),
                )
            )
    gt = COCO(str(DATA / "annotations" / "instances_val2017.json"))
    detections = gt.loadRes(rows)
    bench = COCOeval(gt, detections, "bbox")
    bench.params.catIds = wanted
    bench.evaluate()
    bench.accumulate()
    bench.summarize()
    ap50 = bench.eval["precision"][0, :, :, 0, -1]
    names = dict(zip(COCO_IDS, COCO_NAMES))
    per_class = {
        names[c]: float(val[val >= 0].mean())
        for c, val in zip(bench.params.catIds, ap50.T)
    }
    assert np.isclose(np.mean(list(per_class.values())), bench.stats[1])
    # Count matches at the actual application threshold. COCOeval already
    # accounts for crowd regions, ignored annotations and duplicate matches.
    tp = fp = gt_count = 0
    for item in bench.evalImgs:
        if item is None or list(item["aRng"]) != list(bench.params.areaRng[0]):
            continue
        eligible = (np.asarray(item["dtScores"]) >= cfg.threshold) & ~item["dtIgnore"][
            0
        ].astype(bool)
        found = item["dtMatches"][0] > 0
        tp += int(np.sum(eligible & found))
        fp += int(np.sum(eligible & ~found))
        gt_count += int(np.sum(item["gtIgnore"] == 0))
    point = dict(
        iou=0.50,
        threshold=cfg.threshold,
        tp=tp,
        fp=fp,
        gt=gt_count,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, gt_count),
    )
    print("operating point", point)
    if cfg.save or cfg.mask_report:
        report = dict(
            model=cfg.model.name,
            split="val2017",
            images=len(images),
            preset=cfg.preset,
            num_detections=len(rows),
            max_detections_per_image=100,
            metrics=dict(
                zip(
                    [
                        "AP",
                        "AP50",
                        "AP75",
                        "AP_small",
                        "AP_medium",
                        "AP_large",
                        "AR1",
                        "AR10",
                        "AR100",
                        "AR_small",
                        "AR_medium",
                        "AR_large",
                    ],
                    bench.stats.tolist(),
                )
            ),
            per_class_ap50=per_class,
            operating_point=point,
        )
        if cfg.shared:
            without = {
                int(im.name)
                for im in images
                if not any(
                    a["category_id"] in wanted for a in gt.imgToAnns[int(im.name)]
                )
            }
            alarms = [
                r["image_id"]
                for r in rows
                if r["image_id"] in without and r["score"] >= cfg.threshold
            ]
            report.update(
                evaluated_categories="20 shared VOC/COCO categories, all 5000 images",
                model_sha256=hashlib.sha256(cfg.model.read_bytes()).hexdigest(),
                full_model_classes=len(labels),
                category_ids=wanted,
                max_detections_applied_before_filter=True,
                no_shared_annotation=dict(
                    images=len(without),
                    with_detection=len(set(alarms)),
                    detections=len(alarms),
                ),
            )
        if cfg.wasm:
            report.update(
                wasm=cfg.wasm.name,
                build_hash=digest,
                passes=sorted(set(map(len, dims))),
                min_processed_side=min(min(pair) for r in dims for pair in r),
                max_linear_memory_bytes=max(ram),
            )
        if cfg.compact:
            report.update(
                external_parameter_bytes=0,
                hash_scope="Wasm alone. The C file is the native source, not a runtime input.",
            )
        if cfg.save:
            Path(cfg.save).write_text(json.dumps(report, indent=2) + "\n")
        if cfg.mask_report:
            from coco_masks import compare

            compare(
                gt,
                images,
                raw,
                category_ids,
                wanted,
                report,
                cfg.mask_report,
                cfg.jobs,
                kernel=cfg.wasm if cfg.compact == "duo" else None,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "models/coco80.sbx")
    p.add_argument(
        "--shared",
        action="store_true",
        help="Evaluate the 20 categories shared with VOC",
    )
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--lib", type=Path)
    engine.add_argument("--wasm", type=Path, help="Measure the browser module directly")
    engine.add_argument(
        "--s10",
        action="store_const",
        dest="compact",
        const="s10",
        help="Alias of --compact s10",
    )
    engine.add_argument(
        "--compact",
        choices=("s10", "duo", "weave"),
        help="Evaluate a standalone Wasm on the 20 shared classes",
    )
    p.add_argument(
        "--preset",
        choices=["fast", "balanced", "detail", "quality"],
        default="balanced",
    )
    p.add_argument("--threshold", type=float, default=0.28)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument(
        "--cache", type=Path, help="Optional folder for completed 500-image blocks"
    )
    p.add_argument("--save", type=Path)
    p.add_argument(
        "--mask-report",
        type=Path,
        help="Also measure SwiftMask and filled boxes using COCOeval segm",
    )
    p.set_defaults(
        profile=False, size=None, candidates=None, nms=None, density=None, split="coval"
    )
    main(p.parse_args())
