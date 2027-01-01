"""Score automatic instance masks at the detector's original ranking on COCO."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from swiftmask import GENERIC, WASM, Segmenter
from pycocotools import mask as rle
from pycocotools.cocoeval import COCOeval


def masks(im, boxes, label_map, engine):
    """Use original pixel coordinates and COCO's column-major binary RLE."""
    engine.prepare(im.pixels())
    raster = np.zeros((im.height, im.width), dtype="B", order="F")
    for row in boxes:
        if row["image_id"] != int(im.name):
            raise ValueError("detection and image IDs differ")
        obj = engine.segment(row["xyxy"], label_map.get(row["category_id"], GENERIC))
        x, y, X, Y = obj.xyxy
        roi = raster[y:Y, x:X]
        roi[:] = obj.bits
        mask = rle.encode(raster)
        roi.fill(1)
        fill = rle.encode(raster)
        roi.fill(0)
        info = {key: row[key] for key in ("image_id", "category_id", "score")}
        yield dict(**info, segmentation=mask), dict(**info, segmentation=fill)


def evaluate(gt, rows, categories, image_ids, threshold):
    # Deliberately omit bbox from rows so that loadRes derives the detection
    # area from the mask. An empty prediction keeps its rank and can be an FP.
    bench = COCOeval(gt, gt.loadRes(rows), "segm")
    bench.params.imgIds = image_ids
    bench.params.catIds = categories
    bench.evaluate()
    bench.accumulate()
    bench.summarize()
    precision = bench.eval["precision"][0, :, :, 0, -1]
    per_class = {
        gt.cats[c]["name"]: float(v[v >= 0].mean()) if np.any(v >= 0) else None
        for c, v in zip(bench.params.catIds, precision.T)
    }
    tp = fp = n = 0
    for item in bench.evalImgs:
        if item is None or list(item["aRng"]) != list(bench.params.areaRng[0]):
            continue
        keep = (np.asarray(item["dtScores"]) >= threshold) & ~item["dtIgnore"][
            0
        ].astype(bool)
        matched = item["dtMatches"][0] > 0
        tp += int((keep & matched).sum())
        fp += int((keep & ~matched).sum())
        n += int((item["gtIgnore"] == 0).sum())
    return dict(
        metrics=dict(
            zip(
                (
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
                ),
                bench.stats.tolist(),
            )
        ),
        per_class_ap50=per_class,
        operating_point=dict(
            iou=0.5,
            threshold=threshold,
            tp=tp,
            fp=fp,
            gt=n,
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, n),
        ),
        empty_masks=sum(int(r["area"] == 0) for r in rows),
    )


def compare(
    gt, images, predictions, category_ids, wanted, summary, output, jobs, kernel=None
):
    kernel = kernel or WASM
    from data import VOC_NAMES
    from coco_data import COCO_IDS, COCO_NAMES
    from extra import aliases

    mapping = {
        COCO_IDS[COCO_NAMES.index(aliases.get(v, v))]: i
        for i, v in enumerate(VOC_NAMES)
    }
    local = threading.local()

    def one(pair):
        if not hasattr(local, "engine"):
            local.engine = Segmenter(kernel, wasm=True)
        im, det = pair
        rows = (
            dict(
                image_id=int(im.name),
                category_id=category_ids[int(c)],
                score=float(s),
                xyxy=(x, y, X, Y),
            )
            for x, y, X, Y, c, s in det[:100]
            if category_ids[int(c)] in wanted
        )
        a = list(masks(im, rows, mapping, local.engine))
        return a, min(local.engine.raster)

    sides, mask, fill = [], [], []
    ids = [int(im.name) for im in images]
    assert len(ids) == len(set(ids)) == len(predictions)
    with ThreadPoolExecutor(jobs) as pool:
        for i, (group, side) in enumerate(pool.map(one, zip(images, predictions)), 1):
            sides.append(side)
            for obj, rect in group:
                mask.append(obj)
                fill.append(rect)
            if i % 500 == 0:
                print("automatic masks", i, len(mask), flush=True)
    assert len(mask) == len(fill) == summary["num_detections"]
    assert min(sides) >= 320
    threshold = summary["operating_point"]["threshold"]
    report = dict(
        protocol="COCOeval segm. Frozen detections in score order, global cap 100 before category selection. No ground truth prompts or edits. Filled boxes use the same integer crop, class and score.",
        dataset="COCO",
        split=summary["split"],
        images=len(ids),
        detector=summary["model"],
        detector_wasm=summary["wasm"],
        build_hash=summary["build_hash"],
        preset=summary["preset"],
        mask_program=kernel.name,
        mask_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
        min_processed_side=min(sides),
        category_ids=wanted,
        detections=len(mask),
        mask=evaluate(gt, mask, wanted, ids, threshold),
        filled_box=evaluate(gt, fill, wanted, ids, threshold),
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
