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


def main(cfg):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if cfg.mask_report and not cfg.wasm:
        raise ValueError("the automatic mask benchmark requires a Wasm detector")
    t = time.monotonic()
    images = dataset("coval")
    assert len(images) == 5000
    if cfg.wasm:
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
    if cfg.wasm:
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
        if cfg.save:
            Path(cfg.save).write_text(json.dumps(report, indent=2) + "\n")
        if cfg.mask_report:
            from coco_masks import compare

            compare(
                gt, images, raw, category_ids, wanted, report, cfg.mask_report, cfg.jobs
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
