"""Assemble a local, read-only code browser from the measured release files."""

import json
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
TEMPLATES = {
    "s10": "s10/detector",
    "duo": "s10/detector",
    "pin": "pin/body",
    "seed": "seed/body",
    "c320": "byte/body",
    "byte": "byte/body",
    "fold": "fold/fold",
    "grain": "fold/grain",
    "trit": "lite/body",
    "lite": "lite/body",
    "weave": "sweep/multi",
    "sweep": "sweep/multi",
}
FAST = "50473cd155cb088aa4a99e64ff6a4b3c24fa07e1"
V2 = "ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d"
# Reference implementations only. Provenance of each measured set of weights
# lives separately in results.json, including third-party model exports.
UPSTREAM = {
    "fast": f"dog-qiuqiu/FastestDet/blob/{FAST}/module/detector.py",
    "v1": "dog-qiuqiu/Yolo-Fastest/blob/master/ModelZoo/yolo-fastest-1.1_coco/yolo-fastest-1.1.cfg",
    "v2": f"dog-qiuqiu/Yolo-FastestV2/blob/{V2}/model/detector.py",
    "v5": "ultralytics/yolov5/blob/v7.0/models/segment/yolov5n-seg.yaml",
    "v11": "ultralytics/ultralytics/blob/v8.3.0/ultralytics/cfg/models/11/yolo11-seg.yaml",
}


def local_files(key):
    if key == "swiftmask":
        return {"release": "mask/release/swiftmask.c", "kernel": "mask/kernel.c"}
    if key in ("max", "swiftbox", "pocket", "nano", "coco80"):
        tag = "swiftbox80" if key == "coco80" else "swiftbox"
        return {"release": f"portable/{tag}.cpp", "kernel": "src/core.cpp"}
    files = {"release": f"mini/release/{key}.c"}
    if key == "duo":
        files = {"release": "mask/release/duomask.c", "boxes": "mini/release/duo.c"}
    if key == "c100":
        files["fit"] = "mini/c100/fit.py"
    else:
        files["template"] = f"mini/{TEMPLATES[key]}.c.in"
    if key in ("s10", "duo"):
        files["features"] = "mini/s10/features.h"
    if key == "duo":
        files["masks"] = "mask/kernel.c"
    if key in ("pin", "seed"):
        files["asm"] = f"mini/{key}/detector.S"
    return files


def catalogue(models, *, camera):
    """Use the existing base64/URL assets on the camera. The report stands alone."""
    entries, content = {}, {}
    for key, model in {**models, "swiftmask": {"name": "SwiftMask"}}.items():
        if model.get("family") == "nn":
            family = {
                "fast4": "fast",
                "fast8": "fast",
                "v5w": "v5",
                "v5q": "v5",
                "v11q": "v11",
            }.get(key, key)
            files = {"inference": "benchmarks/reference.py"}
            if model["local_ptq"]:
                w4 = key in ("fast4", "v5w")
                files["w4" if w4 else "int8"] = (
                    "benchmarks/q4.py" if w4 else "benchmarks/quantize.py"
                )
            entry = {
                "name": model["name"],
                "upstream": UPSTREAM[family],
                "focus": {
                    "fast": "fastest",
                    "v5": "segmentation",
                    "v11": "segmentation",
                }.get(family, family),
            }
        else:
            files = local_files(key)
            if "title" in model:
                entry = {"name": model["en"], "zh": model["title"]}
            else:
                entry = {"name": model["name"]}
            if "kernel" in files and key != "swiftmask":
                name = "swiftbox" if key == "max" else key
                entry["weights"] = f"models/{name}.sbx"
            if camera and key != "swiftmask":
                assert model["filename"] == Path(files["release"]).name, key
            if not camera and key != "swiftmask":
                size = (ROOT / files["release"]).stat().st_size
                if "weights" in entry:
                    size += (ROOT / entry["weights"]).stat().st_size
                assert size == model["source_bytes"], key
        entry["files"] = files
        entries[key] = entry
        for role, path in files.items():
            if camera and role in ("release", "asm"):
                # Fetched on demand on the site, already present in the offline demo.
                continue
            content.setdefault(path, (ROOT / path).read_bytes().decode("utf-8"))
    if not camera:
        scenes = "benchmarks/scenes.py"
        entries["semantic"] = {
            "name": "ADE20K · Semantic segmentation",
            "zh": "ADE20K · 语义分割",
            "files": {"semantic": scenes},
            "focus": "semantic",
        }
        content[scenes] = (ROOT / scenes).read_text()
    return {"entries": entries, "content": content}


def build(models, *, camera=False):
    def literal(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )

    css = (WEB / "source_view.css").read_text()
    js = (WEB / "source_view.js").read_text()
    return js.replace("__READER_CSS__", literal(css)).replace(
        "__SOURCE_FILES__", literal(catalogue(models, camera=camera))
    )
