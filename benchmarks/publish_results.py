"""Validate the complete evaluation matrix and publish data-only JSON and CSV."""

import argparse
import csv
import gzip
import json
import platform
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from suite import (
    ROOT,
    WORK,
    INTERNAL,
    MINI,
    MASK,
    COCO_NAMES,
    DOMAINS,
    digest,
    detector_files,
    directory,
)
from reference import SEG_NETS
from score import OUT as SCORES, selections, ART, point
import transfer
from latency import cpu_name, timing as summarize_samples

sys.path.insert(0, str(ROOT / "web"))
from bundle import CATEGORIES
from swiftbox_mini import RASTERS

BOX = (
    "voc07",
    "coco",
    "rem",
    "oid",
    *DOMAINS,
    "night",
    "penn",
    "drone",
    "dronetest",
    "kitti",
    *ART,
    *transfer.BOXES,
)
MASKS = ("voc07", "coco", "rem", "oid", "penn", "kitti", "pets", "ade", *transfer.MASKS)
TASKS = {"box": BOX, "mask": MASKS}
N = {
    "voc07": 4952,
    "coco": 5000,
    "rem": 5000,
    "oid": 41620,
    "penn": 170,
    "kitti": 200,
    "night": 2563,
    "drone": 548,
    "dronetest": 1610,
    "pets": 3669,
    "ade": 2000,
    "clipart": 500,
    "comic": 1000,
    "watercolor": 1000,
    "sketch": 992,
    "weather": 961,
    "painting": 954,
    "tattoo": 918,
    "handmake": 961,
    "cartoon": 1996,
    **transfer.SIZES,
}
TITLES = {
    "max": "Max",
    "duo": "Duo",
    "s10": "S10",
    "weave": "Weave",
    "sweep": "Sweep",
    "lite": "Lite",
    "trit": "Trit",
    "fold": "Fold",
    "grain": "Grain",
    "byte": "Byte",
    "c320": "C 568",
    "seed": "Seed",
    "pin": "Pin",
    "c100": "C100",
    "nano": "Nano",
    "pocket": "Pocket",
    "coco80": "COCO 80",
    "fast4": "FastestDet W4",
    "fast8": "FastestDet INT8",
    "fast": "FastestDet FP32",
    "v1": "YOLO-Fastest 1.1 INT8",
    "v2": "YOLO-FastestV2",
    "v5w": "YOLOv5n-seg W4",
    "v5q": "YOLOv5n-seg INT8",
    "v5": "YOLOv5n-seg FP32",
    "v11q": "YOLO11n-seg INT8",
    "v11": "YOLO11n-seg FP32",
}
BASE = "https://github.com/NJU-SOARLAB/HeurSwiftBox"
SOURCES = {
    "fast": "https://github.com/dog-qiuqiu/FastestDet/tree/50473cd155cb088aa4a99e64ff6a4b3c24fa07e1/example/onnx-runtime",
    "v1": "https://huggingface.co/Thefalley/yolo-fastest-1.1-320-int8-qop/tree/b95d5aaa45d3a7cb272ee49260583bea753e174d",
    "v2": "https://github.com/dog-qiuqiu/Yolo-FastestV2/tree/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d/sample/ncnn",
    "v5": "https://huggingface.co/mobilint/YOLOv5n-seg/tree/bf448a62a767e7b2d00cf6ca5155b9cf579aef0d",
    "v11": "https://huggingface.co/unileon-robotics/YOLO11-ONNX/tree/0e2a3f195ae62a25bc038ee9665b8e4ac5b98793/dynamic",
}
SPLIT_SOURCES = {
    **transfer.SOURCES,
    "voc07": "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/",
    "coco": "https://cocodataset.org/#detection-eval",
    "rem": "https://github.com/kdexd/coco-rem",
    "oid": "https://storage.googleapis.com/openimages/web/evaluation.html",
    "night": "https://github.com/cs-chan/Exclusively-Dark-Image-Dataset",
    "penn": "https://www.cis.upenn.edu/~jshi/ped_html/",
    "drone": "https://github.com/VisDrone/VisDrone-Dataset",
    "kitti": "https://www.cvlibs.net/datasets/kitti/eval_semseg.php",
    "pets": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
    "ade": "https://sceneparsing.csail.mit.edu/",
    **{
        k: "https://github.com/naoto0804/cross-domain-detection/tree/master/datasets"
        for k in ART
    },
    **{
        k: "https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o"
        for k in DOMAINS
    },
}
SPLIT_SOURCES["dronetest"] = SPLIT_SOURCES["drone"]
NAMES = {
    "voc07": "PASCAL VOC 2007 test",
    "coco": "COCO 2017 val",
    "rem": "COCO-ReM val",
    "oid": "Open Images V5 val",
    "night": "ExDark test",
    "nyu": "NYU Depth V2 test",
    **{k: "COCO-O " + ("handmade" if k == "handmake" else k) for k in DOMAINS},
    "clipart": "Clipart1k test",
    "comic": "Comic2k test",
    "watercolor": "Watercolor2k test",
    "peopleart": "People-Art test excluding VOC photos",
    "penn": "Penn-Fudan all",
    "crowd": "CrowdHuman val",
    "mots": "MOTS20 train frames",
    "kitti": "KITTI instance train",
    "drone": "VisDrone2019-DET val",
    "dronetest": "VisDrone2019-DET test-dev",
    **{k: "DAWN v3 " + k for k in transfer.DAWN},
    "thermal": "ODinW Thermal Dogs and People test",
    "vehicles": "ODinW Vehicles Open Images test",
    "aerial": "ODinW Aerial Maritime Drone tiled test",
    "cub": "CUB-200-2011 test",
    "pets": "Oxford-IIIT Pet test",
    "ade": "ADE20K val",
}
assert NAMES.keys() == N.keys() == SPLIT_SOURCES.keys() == set(BOX) | set(MASKS)
REPORT = ROOT / "reports"
OUTPUT = REPORT / "benchmarks"


@lru_cache(None)
def read(p):
    return json.loads(Path(p).read_bytes())


def stats(path):
    data = Path(path).read_bytes()
    return dict(
        name=path.name,
        bytes=len(data),
        gzip=len(gzip.compress(data, compresslevel=9, mtime=0)),
        sha256=digest(path),
    )


def price(key):
    """Sum separately stored artifacts. A combined Duo binary is counted exactly once."""
    meta = read(REPORT / "sizes.json")
    files = detector_files(key)
    own = key in INTERNAL
    names = [stats(p) for p in files]
    cost = sum(n["bytes"] for n in names)
    gz = sum(n["gzip"] for n in names)
    model = dict(
        name=TITLES[key],
        family="swift" if own else "nn",
        classes=20 if own and key != "coco80" else 80,
        files=names,
        hash=digest(*files),
        mask=key in SEG_NETS or own,
    )
    if own:
        rec = (
            meta["segmentation"]["duomask"]
            if key == "duo"
            else meta["detectors"]["swiftbox" if key == "max" else key]
        )
        assert (
            rec["wasm_with_parameters"] == cost
            and rec.get("wasm_sha256", names[-1]["sha256"]) == names[-1]["sha256"]
        )
        if key in MINI:
            shape = (
                " × ".join(map(str, RASTERS[key])) if key in RASTERS else "≥320 × ≥320"
            )
        else:
            shape = "18 × ≥320"
        data = meta["detectors"]["swiftbox" if key == "max" else key]
        model.update(
            source=BASE,
            engine="Wasmtime",
            shape=shape,
            params=data.get(
                "embedded_table_bytes", data.get("external_parameter_bytes")
            ),
            parameter_format="C literal" if key in MINI else "SBX",
            source_bytes=rec["source_with_parameters"],
            language=rec["source_language"],
        )
        if key in ("pin", "seed"):
            code = stats(ROOT / f"build/mini/{key}-x64.bin")
            assert data["x86_64_text_with_parameters"] == code["bytes"]
            model["native_text"] = code
    else:
        from footprint import convolution_stats

        preset = "fast" if key.startswith("fast") else key.rstrip("wq")
        onnx = key != "v2"
        size = dict(fast=352, v1=320, v2=352, v5=640, v11=320)[preset]
        if onnx:
            import onnx as ox

            initializers = ox.load(files[0]).graph.initializer
            params = sum(
                len(t.raw_data) if t.raw_data else ox.numpy_helper.to_array(t).nbytes
                for t in initializers
            )
        else:
            params = files[1].stat().st_size
        model.update(
            source=SOURCES[preset],
            engine="ONNX Runtime" if onnx else "ncnn",
            params=params,
            parameter_format="ONNX initializers" if onnx else "ncnn bin",
            local_ptq=key in {"fast4", "fast8", "v5w", "v5q", "v11q"},
            shape=f"{size} × {size}",
            **convolution_stats(preset, size),
        )
    model["box"] = dict(bytes=cost, gzip=gz)
    if model["mask"]:
        extra = own and key != "duo"
        model["mask_cost"] = dict(
            bytes=cost + (MASK.stat().st_size if extra else 0),
            gzip=gz + (stats(MASK)["gzip"] if extra else 0),
        )
        if own:
            model["mask_source_bytes"] = model["source_bytes"] + (
                meta["segmentation"]["swiftmask"]["source_with_parameters"]
                if extra
                else 0
            )
    return model


def assert_legacy(row):
    name, task, key = row["model"], row["task"], row["split"]
    if name not in INTERNAL or key not in ("voc07", "coco"):
        return
    if task == "mask":
        if name not in ("duo", "s10", "weave", "max"):
            return
        base = "voc07-test-" if key == "voc07" else "coco-val-"
        prior = read(
            REPORT / "masks" / (base + ("auto" if name == "max" else name) + ".json")
        )["mask"]
    elif key == "voc07":
        if name in ("coco80", "pocket", "nano"):
            return
        prior = (
            read(REPORT / "web/swiftbox-quality.json")
            if name == "max"
            else read(REPORT / "mini/eval.json")["models"][name]
        )["ranking"]
    else:
        if name not in ("duo", "s10", "weave", "max", "coco80"):
            return
        base = "web-shared-" if row["view"] == "common" else "web-"
        prior = read(
            REPORT / "coco" / (base + ("swiftbox" if name == "max" else name) + ".json")
        )
    if key == "voc07":
        np.testing.assert_allclose(
            row["metrics"]["AP50"], prior["map07"], rtol=0, atol=2e-10
        )
    else:
        for metric in ("AP", "AP50", "AP75", "AR100"):
            np.testing.assert_allclose(
                row["metrics"][metric], prior["metrics"][metric], rtol=0, atol=2e-10
            )


def validate(row, model):
    assert row["program"] == model["hash"]
    if row["split"] == "oid" and row["task"] == "mask":
        assert row.get("mask_input") == "detector_raster"
    assert int(row["photos"]) == (
        210 if row["split"] == "voc07" and row["task"] == "mask" else N[row["split"]]
    )
    assert row["scope"] == len(row["by_class"])
    assert row["classes"] == sum(c["gt"] > 0 for c in row["by_class"])
    assert len(set(c["label"] for c in row["by_class"])) == row["scope"]
    assert row["gt"] == sum(c["gt"] for c in row["by_class"])
    for k, average in row["metrics"].items():
        assert average is None or 0 <= average <= 1 + 1e-10
        if average is None:
            continue
        v = [c for c in row["by_class"] if c["gt"] and c["metrics"].get(k) is not None]
        weight = [c["gt"] if row["protocol"] == "trimap" else 1 for c in v]
        assert (
            abs(np.average([c["metrics"][k] for c in v], weights=weight) - average)
            < 1e-10
        )
    if "curve" in row:
        tp, fp = row["curve"]
        assert len(tp) == len(fp) == 101 and max(tp) <= row["gt"]
        assert (np.diff(row["curve"], axis=1) <= 0).all()
        point = row["at25"]
        for k in ("tp", "fp"):
            assert sum(d[k] for d in row["by_class"]) == point[k]
        assert tp[25] == point["tp"] and fp[25] == point["fp"]
        assert row["gt"] == point["tp"] + point["fn"]
    assert_legacy(row)


def matrix(models, partial):
    table = []
    common = {}
    for task, keys in TASKS.items():
        for key in keys:
            for name, model in models.items():
                if task == "mask" and not model["mask"]:
                    continue
                path = SCORES / name / f"{key}-{task}.json"
                if partial and not path.is_file():
                    continue
                data = read(path)
                views = ["common"]
                if key == "ade":
                    if model["classes"] == 80:
                        views.append("full")
                elif key not in ("oid", "pets"):
                    views = list(selections(name, key))
                assert [row["view"] for row in data] == views
                cache = read(directory(name, key) / "manifest.json")
                assert (
                    cache["digest"] == model["hash"]
                    and cache["min_processed_side"] >= 320
                )
                assert cache["images"] == N[key]
                for row in data:
                    assert (row["split"], row["model"], row["task"]) == (
                        key,
                        name,
                        task,
                    )
                    validate(row, model)
                    ids = (key, task, row["view"])
                    counts = {c["label"]: c["gt"] for c in row["by_class"]}
                    assert counts == common.setdefault(ids, counts)
                    table.append(row)
    return table


def prompts():
    examples = []
    for key in ("voc07-test", "voc12-val"):
        generic = read(REPORT / f"masks/{key}-generic.json")
        labeled = read(REPORT / f"masks/{key}-prompt.json")
        assert generic["mask_sha256"] == labeled["mask_sha256"] == digest(MASK)
        examples.append(
            dict(
                name=key,
                images=labeled["images"],
                instances=labeled["instances"],
                box=labeled["box_mean_iou"],
                generic=generic["mean_iou"],
                labeled=labeled["mean_iou"],
            )
        )
    return examples


def timing(models, partial):
    desktop = {}
    browser = {}
    ort = None
    inputs, cores = set(), set()

    def check(series, task, length):
        assert len(series["samples_ms"]) == length
        for key, value in summarize_samples(series["samples_ms"]).items():
            np.testing.assert_allclose(value, series[key], atol=1e-9, rtol=0)
        assert 0 <= series["mask_frames"] <= length and series["total_boxes"] > 0
        assert (series["mask_frames"] > 0) == (task == "mask")

    for name, model in models.items():
        desktop[name] = {}
        for task in ("box", "mask"):
            if task == "mask" and not model["mask"]:
                continue
            path = WORK / f"latency/{name}-{task}.json"
            if partial and not path.is_file():
                continue
            d = read(path)
            assert d["hash"] == model["hash"] and d["count"] == 128 and d["rounds"] == 2
            assert d["thread_utilization"] >= 0.9, (name, task, d["thread_utilization"])
            check(d, task, d["count"] * d["rounds"])
            assert d["cpu"] == cpu_name() and len(d["cpuset"]) == 1
            assert len(set(d["photos"])) == d["count"]
            cores.add(tuple(d["cpuset"]))
            inputs.add(tuple(d["photos"]))
            desktop[name][task] = d
        if name == "v2":
            continue
        path = WORK / f"browser/{name}.json"
        if partial and not path.is_file():
            continue
        b = read(path)
        assert b["hash"] == model["hash"] and b["count"] == 64 and b["rounds"] == 2
        assert b["photos"] == desktop[name]["box"]["photos"][:64]
        assert bool(b.get("mask")) == model["mask"]
        assert b["cpu"] == cpu_name() and len(b["cpuset"]) == 1
        cores.add(tuple(b["cpuset"]))
        assert len(b["check"]["cpu_matches"]) == 2
        assert min(x["iou"] for x in b["check"]["cpu_matches"]) >= 0.5
        assert bool(b["ort"]) == (name not in INTERNAL)
        for task in ("box", "mask"):
            if task in b:
                check(b[task], task, b["count"] * b["rounds"])
                assert b[task]["linear_bytes"] == sum(b[task]["linear_memories"]) > 0
        if b["ort"]:
            if ort:
                assert b["ort"] == ort
            ort = b["ort"]
        browser[name] = b
    if not partial:
        assert len(inputs) == len(cores) == 1 and ort and len(ort) == 3
    return dict(cpu=desktop, browser=browser, ort_web=ort)


def rounded(value):
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, float):
        return round(value, 10)
    return value


def confidence(table, partial):
    """Join intervals only after verifying every observed score and pair."""
    groups = {}
    methods = {}
    for source, key in (
        ("bootstrap.json", "voc07-box-common"),
        ("bootstrap-mask.json", "voc07-mask-common"),
        ("coco-intervals.json", "coco"),
    ):
        if partial and not (WORK / source).is_file():
            continue
        raw = read(WORK / source)
        assert raw["draws"] == 2000 and raw["seed"] == 498213
        methods[key] = raw["method"]
        if key == "coco":
            groups.update(raw["groups"])
        else:
            groups[key] = {k: raw[k] for k in ("scores", "differences")}
    wanted = {}
    for row in table:
        if row["split"] in ("voc07", "coco", "rem"):
            key = "-".join(row[k] for k in ("split", "task", "view"))
            wanted.setdefault(key, {})[row["model"]] = row["metrics"]["AP50"]
    if not partial:
        assert groups.keys() == wanted.keys() and len(groups) == 10
    for key, group in groups.items():
        scores = group["scores"]
        differences = group["differences"]
        assert scores.keys() == differences.keys()
        if not partial:
            assert scores.keys() == wanted[key].keys()
        for a, (x, low, high) in scores.items():
            assert 0 <= low <= high <= 1 and abs(x - wanted[key][a]) < 1e-12
            assert differences[a].keys() == scores.keys() - {a}
            for b, (delta, lo, hi) in differences[a].items():
                assert -1 <= lo <= hi <= 1
                assert abs(delta - (x - scores[b][0])) < 1e-12
                np.testing.assert_allclose(
                    differences[b][a], [-delta, -hi, -lo], atol=1e-12, rtol=0
                )
    return dict(draws=2000, seed=498213, metric="AP50", methods=methods, groups=groups)


def export(partial=False):
    models = {k: price(k) for k in TITLES}
    table = matrix(models, partial)
    pairs = confidence(table, partial)
    environment = dict(
        cpu=cpu_name(),
        os=platform.system() + " " + platform.machine(),
        python=platform.python_version(),
        packages={
            k: version(k)
            for k in (
                "numpy",
                "pillow",
                "opencv-python-headless",
                "pycocotools",
                "wasmtime",
                "onnx",
                "onnxruntime",
                "ncnn",
                "h5py",
                "scipy",
                "playwright",
            )
        },
        ort_web="1.31.1",
    )
    audit = read(WORK / "audit.json") if (WORK / "audit.json").exists() else None
    if not partial:
        assert audit
        assert set(audit["splits"]) == set(N) - {"rem"}
        assert audit["entries"] == sum(N.values()) - N["rem"]
    return rounded(
        dict(
            schema=1,
            partial=partial,
            environment=environment,
            units="Raw file bytes, milliseconds per frame and frames per second. Accuracy is a fraction. Curve rows are TP and FP at thresholds 0 to 1 in increments of 0.01.",
            models=models,
            mask_program=stats(MASK),
            sources=SPLIT_SOURCES,
            dataset_names=NAMES,
            zh=dict(zip(COCO_NAMES, CATEGORIES[80].split(), strict=True)),
            splits=N,
            rows=table,
            bootstrap=pairs,
            timing=timing(models, partial),
            prompt=prompts(),
            audit=audit,
        )
    )


def save_csv(path, records):
    keys = dict.fromkeys(k for record in records for k in record)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def save(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(
        json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    )
    summary = []
    classes = []
    for row in data["rows"]:
        model = row["model"]
        task = row["task"]
        header = {k: row[k] for k in ("split", "view", "task", "protocol", "model")}
        m = data["models"][model]
        price = m["box" if task == "box" else "mask_cost"]
        header.update(
            dataset_name=data["dataset_names"][row["split"]],
            model_name=m["name"],
            family=m["family"],
            model_classes=m["classes"],
            **price,
        )
        timing = {}
        web = data["timing"]["browser"].get(model)
        if web:
            timing["browser_shared_runtime_bytes"] = sum(
                f["bytes"] for f in web["ort"].values()
            )
        for key in ("cpu", "browser"):
            d = data["timing"][key].get(model, {}).get(task, {})
            timing.update(
                {
                    key + "_" + k: d[k]
                    for k in (
                        "p50",
                        "p95",
                        "mean",
                        "fps",
                        "init_ms",
                        "peak_rss",
                        "peak_increase",
                        "mask_frames",
                        "linear_bytes",
                    )
                    if k in d
                }
            )
        key = "-".join(row[k] for k in ("split", "task", "view"))
        group = data["bootstrap"]["groups"].get(key)
        bounds = (
            group["scores"][model][1:]
            if group and model in group["scores"]
            else [None, None]
        )
        summary.append(
            dict(
                **header,
                source_bytes=m.get(
                    "source_bytes" if task == "box" else "mask_source_bytes"
                ),
                native_box_text_bytes=m.get("native_text", {}).get("bytes"),
                model_data_bytes=m.get("params"),
                convolutions=m.get("convolutions"),
                conv_parameters=m.get("conv_parameters"),
                conv_macs=m.get("conv_macs"),
                images=row["photos"],
                verified_images=row.get("verified_images"),
                active_classes=row["classes"],
                scope=row["scope"],
                gt=row["gt"],
                **row["metrics"],
                AP50_lo95=bounds[0],
                AP50_hi95=bounds[1],
                **{k + "_at_025": v for k, v in row.get("at25", {}).items()},
                **timing,
            )
        )
        for d in row["by_class"]:
            values = {k + "_at_025": d[k] for k in ("tp", "fp") if k in d}
            if "curve" in row:
                diagnostic = point(d["tp"], d["fp"], d["gt"])
                if not d["gt"]:
                    diagnostic.update(recall=None, f1=None)
                values.update(
                    {k + "_at_025": rounded(v) for k, v in diagnostic.items()}
                )
            classes.append(
                dict(**header, label=d["label"], gt=d["gt"], **d["metrics"], **values)
            )
    save_csv(folder / "summary.csv", summary)
    save_csv(folder / "classes.csv", classes)
    print(folder, len(summary), "results", len(classes), "classes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--draft",
        action="store_true",
        help="Write only completed rows to the temporary work directory",
    )
    args = p.parse_args()
    save(export(args.draft), WORK / "draft" if args.draft else OUTPUT)
