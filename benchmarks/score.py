"""Score cached CPU predictions. Export complete splits, per-class AP and TP/FP curves."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import time

import numpy as np

from suite import (
    COCO_IDS,
    COCO_NAMES,
    DOMAINS,
    INTERNAL,
    SETS,
    SHARED,
    WORK,
    VOC_TO_COCO,
    annotation_file,
    detector_files,
    digest,
    images,
    results,
    write_json,
)
from data import evaluate
import transfer

ART = ("clipart", "watercolor", "comic")
COCO_LABELS = dict(zip(COCO_IDS, COCO_NAMES))
V_IDS = [COCO_IDS[i] for i in VOC_TO_COCO]
THRESHOLDS = np.arange(101) / 100.0
OUT = WORK / "scores"


def selections(model, key):
    if key == "penn":
        return {"common": [1]}
    if key in transfer.SIZES:
        full = transfer.labels(key)
        common = [cat for cat in full if cat in SHARED]
        if common == full:
            return {"common": common}
    elif key in ("drone", "dronetest"):
        # people (including seated) and pedestrians are merged.
        common = [1, 2, 3, 4, 6]
        full = common + [8]
    elif key == "kitti":
        common = [1, 2, 3, 4, 6, 7]
        full = common + [8]
    elif key == "night":
        common = [1, 2, 3, 4, 6, 9, 17, 18, 44, 62]
        full = common + [47]
    elif key == "voc07":
        return {"common": V_IDS}
    elif key in ART:
        from extras import art_labels

        return {"common": art_labels(key)}
    else:
        common, full = SHARED, COCO_IDS
    views = {"common": common}
    if model not in INTERNAL or model == "coco80":
        views["full"] = full
    return views


def point(tp, fp, gt):
    return dict(
        tp=tp,
        fp=fp,
        fn=gt - tp,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(gt, 1),
        f1=2 * tp / max(tp + fp + gt, 1),
    )


def curve(values):
    """Count at >= t after matching at IoU 0.50. Ranking itself never uses a UI cutoff."""
    scores, hits = values
    tp = np.sort(scores[hits])
    fp = np.sort(scores[~hits])
    return np.stack([len(s) - np.searchsorted(s, THRESHOLDS) for s in (tp, fp)])


def catalog(acc, requested, split, model, task, photos, protocol):
    report = []
    for view, categories in requested.items():
        selected = [acc[c] for c in categories]
        active = [d for d in selected if d["gt"]]
        if not active:
            raise ValueError("No eligible annotations")
        # COCOeval averages the valid cells in each area slice. Each valid class
        # contributes the same ten IoU rows (and 101 recall points for AP).
        avg = {}
        for key in active[0]["metrics"]:
            vals = [d["metrics"][key] for d in active if d["metrics"][key] is not None]
            avg[key] = float(np.mean(vals)) if vals else None
        gt = sum(d["gt"] for d in selected)
        curves = np.sum([d["curve"] for d in selected], axis=0)
        counts = curves.tolist()
        classes = []
        for cat, entry in zip(categories, selected):
            tp, fp = map(int, entry["curve"][:, 25])
            classes.append(
                dict(
                    label=COCO_LABELS[cat],
                    gt=entry["gt"],
                    metrics=entry["metrics"],
                    tp=tp,
                    fp=fp,
                )
            )
        assert int(curves[0].max()) <= gt
        assert (np.diff(curves, axis=1) <= 0).all()
        report.append(
            dict(
                split=split,
                task=task,
                view=view,
                model=model,
                photos=photos,
                protocol=protocol,
                classes=len(active),
                scope=len(categories),
                gt=gt,
                metrics=avg,
                at25=point(counts[0][25], counts[1][25], gt),
                curve=counts,
                by_class=classes,
            )
        )
    return report


def voc_metrics(photos, candidates, labels, field="bbox"):
    m50, trace = evaluate(photos, candidates, names=labels, details=True, verbose=False)
    m75 = evaluate(photos, candidates, names=labels, overlap=0.75, verbose=False)
    output = {}
    for n, cat in enumerate(labels):
        gt = m50["totals"][n]
        metrics = dict(
            AP50=m50["per_class_ap07"][n],
            AP75=m75["per_class_ap07"][n],
            integral50=m50["per_class_ap"][n],
            integral75=m75["per_class_ap"][n],
        )
        if not gt:
            metrics = {k: None for k in metrics}
        output[cat] = dict(
            gt=gt,
            metrics=metrics,
            curve=curve((trace[n][:, 0], trace[n][:, 1].astype(bool))),
        )
    return output


def paired(photos, name, key):
    for photo, (ident, boxes) in zip(photos, results(name, key), strict=True):
        if photo.name != ident:
            raise ValueError((photo.name, ident))
        if not np.all(np.diff(boxes[:, 5]) <= 0):
            raise ValueError("Not ranked")
        yield boxes


def category_indices(labels):
    table = np.full(len(COCO_IDS), -1, dtype=np.int32)
    for i, cat in enumerate(labels):
        table[COCO_IDS.index(cat)] = i
    return table


def relabel(boxes, table):
    labels = table[boxes[:, 4].astype(int)]
    keep = labels >= 0
    mapped = boxes[keep]
    mapped[:, 4] = labels[keep]
    return mapped


def voc_score(name, key):
    views = selections(name, key)
    labels = views["common"]
    table = category_indices(labels)
    if key == "voc07":
        photos = images(key)
    else:
        from extras import photos_for

        photos = photos_for(key)
    candidates = [relabel(b, table) for b in paired(photos, name, key)]
    acc = voc_metrics(photos, candidates, labels)
    return catalog(acc, views, key, name, "box", len(photos), "voc11")


def values(x):
    x = x[x >= 0]
    return float(x.mean()) if x.size else None


def measure(ev, j):
    p = ev.eval["precision"][:, :, j]
    r = ev.eval["recall"][:, j]
    return dict(
        AP=values(p[:, :, 0, -1]),
        AP50=values(p[0, :, 0, -1]),
        AP75=values(p[5, :, 0, -1]),
        APs=values(p[:, :, 1, -1]),
        APm=values(p[:, :, 2, -1]),
        APl=values(p[:, :, 3, -1]),
        AR1=values(r[:, 0, 0]),
        AR10=values(r[:, 0, 1]),
        AR100=values(r[:, 0, 2]),
        ARs=values(r[:, 1, 2]),
        ARm=values(r[:, 2, 2]),
        ARl=values(r[:, 3, 2]),
    )


def coco_eval(gt, by_cat, ids, kind, paired_trace=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Evaluate small category batches to bound peak RSS. Keep image IDs and the
    # order of equally scored detections identical to a full COCOeval run.
    acc = {}
    for start in range(0, len(ids), 8):
        cats = ids[start : start + 8]
        entries = [e for cat in cats for e in by_cat[cat]]
        with redirect_stdout(StringIO()):
            if entries:
                dt = gt.loadRes(entries)
            else:
                dt = COCO()
                dt.dataset = {
                    "categories": gt.dataset["categories"],
                    "images": gt.dataset["images"],
                    "annotations": [],
                }
                dt.createIndex()
            ev = COCOeval(gt, dt, kind)
            ev.params.catIds = cats
            ev.evaluate()
            ev.accumulate()
        n = len(ev.params.imgIds)
        for j, cat in enumerate(ev.params.catIds):
            truth = 0
            scores = []
            hit = []
            if paired_trace is not None:
                positives = np.zeros(n, dtype="i")
                owners = []
            offset = j * n * len(ev.params.areaRng)
            for ix, sample in enumerate(ev.evalImgs[offset : offset + n]):
                if sample is None:
                    continue
                count = int((sample["gtIgnore"] == 0).sum())
                truth += count
                if paired_trace is not None:
                    positives[ix] = count
                if not sample["dtScores"]:
                    continue
                good = ~sample["dtIgnore"][0].astype(bool)
                scores.extend(np.asarray(sample["dtScores"])[good])
                hit.extend(sample["dtMatches"][0, good] > 0)
                if paired_trace is not None:
                    owners.extend([ix] * int(good.sum()))
            if paired_trace is not None:
                order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
                paired_trace[cat] = (
                    np.asarray(owners, dtype="i")[order],
                    np.asarray(hit, dtype=bool)[order],
                    positives,
                )
            acc[cat] = dict(
                gt=truth,
                metrics=measure(ev, j),
                curve=curve((np.asarray(scores, float), np.asarray(hit, bool))),
            )
            assert bool(truth) == (acc[cat]["metrics"]["AP"] is not None)
        del ev, dt
    return acc


def get_gt(key):
    from pycocotools.coco import COCO

    with redirect_stdout(StringIO()):
        if key in ("coco", "rem", *DOMAINS):
            obj = COCO(str(annotation_file(key)))
        else:
            from extras import coco_gt

            obj = COCO()
            obj.dataset = coco_gt(key)
            obj.createIndex()
    if min(obj.anns) <= 0 or len(obj.anns) != len(obj.dataset["annotations"]):
        raise ValueError("COCOeval needs distinct positive annotation IDs")
    return obj


def coco_score(name, key, task, paired_trace=None):
    gt = get_gt(key)
    views = selections(name, key)
    ids = sorted(set(i for group in views.values() for i in group))
    check = set()
    by_cat = defaultdict(list)
    if task == "box":
        for ident, boxes in results(name, key):
            ident = int(ident)
            assert ident not in check
            check.add(ident)
            for x, y, X, Y, c, s in boxes[:100]:
                cat = COCO_IDS[int(c)]
                if cat in ids:
                    by_cat[cat].append(
                        dict(
                            image_id=ident,
                            category_id=cat,
                            bbox=[float(x), float(y), float(X - x), float(Y - y)],
                            score=float(s),
                        )
                    )
    elif task == "mask":
        if key in ("mots", "nyu"):
            from transfer_masks import instance_rows as mask_rows
        elif key == "kitti":
            from scenes import kitti_rows as mask_rows
        else:
            from masks import mask_rows
        for ident, rows in mask_rows(name, key):
            assert ident not in check
            check.add(ident)
            for row in rows:
                by_cat[row["category_id"]].append(row)
    else:
        raise ValueError(task)
    assert set(gt.imgs) == check
    metrics = coco_eval(
        gt, by_cat, ids, "bbox" if task == "box" else "segm", paired_trace
    )
    return catalog(metrics, views, key, name, task, len(check), "coco")


def score(name, key, task):
    t = time.monotonic()
    if key == "cub":
        from transfer_masks import localization

        rows = localization(name, task)
    elif key in ("voc07", "peopleart", *ART):
        if task == "mask":
            from masks import voc_masks

            rows = voc_masks(name)
        else:
            rows = voc_score(name, key)
    elif key == "oid":
        from open_images import score_open

        rows = score_open(name, task)
    elif key == "ade":
        from scenes import semantic

        rows = semantic(name)
    elif key == "pets":
        from masks import pets

        rows = pets(name)
    else:
        rows = coco_score(name, key, task)
    for row in rows:
        row["program"] = digest(*detector_files(name))
        print(
            name,
            task,
            key,
            row["view"],
            row["classes"],
            row["gt"],
            round(100 * row["metrics"].get("AP50", row["metrics"].get("mIoU", 0)), 4),
            round(time.monotonic() - t, 1),
            "s",
            flush=True,
        )
    write_json(OUT / name / f"{key}-{task}.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=[*SETS, "rem"])
    p.add_argument("--task", choices=("box", "mask"), default="box")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    for name in args.models:
        for key in args.splits:
            path = OUT / name / f"{key}-{args.task}.json"
            if args.resume and path.exists():
                import json

                if json.loads(path.read_bytes())[0]["program"] == digest(
                    *detector_files(name)
                ):
                    continue
            score(name, key, args.task)
