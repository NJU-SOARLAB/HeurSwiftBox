"""Common inputs and label maps for the optional offline comparison suite."""

from pathlib import Path
import hashlib
import json
import os
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("python", "tools", "training", "mini")]
os.environ["SB_COCO"] = "0"  # never change the meaning of a VOC label
from data import VOC_NAMES, Image, dataset, DATA, WORK
from coco_data import COCO_NAMES, COCO_IDS
from swiftbox_mini import MULTIPLE, RASTERS, VARIANTS

cv2.setNumThreads(1)
MODELS = Path(os.environ.get("SB_REFERENCES", DATA / "references"))
DOMAINS = ("sketch", "weather", "cartoon", "painting", "tattoo", "handmake")
SETS = ("voc07", "coco", *DOMAINS)
ALIASES = dict(
    aeroplane="airplane",
    motorbike="motorcycle",
    diningtable="dining_table",
    sofa="couch",
    pottedplant="potted_plant",
    tvmonitor="tv",
)
VOC_TO_COCO = np.asarray(
    [COCO_NAMES.index(ALIASES.get(name, name)) for name in VOC_NAMES]
)
COCO_TO_VOC = np.full(80, -1, dtype="i")
COCO_TO_VOC[VOC_TO_COCO] = np.arange(20)
SHARED = sorted(COCO_IDS[i] for i in VOC_TO_COCO)
INTERNAL = {
    **{name: (f"mini/release/{name}.wasm",) for name in VARIANTS},
    "duo": ("mask/release/duomask.wasm",),
    "max": ("models/swiftbox.sbx", "build/swiftbox.wasm"),
    "nano": ("models/nano.sbx", "build/swiftbox.wasm"),
    "pocket": ("models/pocket.sbx", "build/swiftbox.wasm"),
    "coco80": ("models/coco80.sbx", "build/swiftbox80.wasm"),
}
MINI = VARIANTS
MASK = ROOT / "mask/release/swiftmask.wasm"


def digest(*paths):
    sha = hashlib.sha256()
    for p in paths:
        sha.update(Path(p).read_bytes())
    return sha.hexdigest()


def annotation_file(key):
    if key == "coco":
        return DATA / "annotations/instances_val2017.json"
    if key == "rem":
        return DATA / "rem/instances_valrem.json"
    if key in DOMAINS:
        return DATA / "ood_coco" / key / "annotations/instances_val2017.json"
    raise ValueError(key)


def images(key):
    if key in ("voc07", "dev"):
        return dataset("test" if key == "voc07" else "dev")
    if key in ("coco", "rem"):
        return dataset("coval")
    path = annotation_file(key)
    meta = json.loads(path.read_bytes())
    assert {c["id"]: c["name"].replace(" ", "_") for c in meta["categories"]} == dict(
        zip(COCO_IDS, COCO_NAMES)
    )
    return [
        Image(
            str(im["id"]),
            str(path.parents[1] / "val2017" / im["file_name"]),
            im["width"],
            im["height"],
            None,
        )
        for im in sorted(meta["images"], key=lambda x: x["id"])
    ]


def read_image(record):
    """Decode the same source pixels for every method. Limit huge OOD photos as on the site."""
    im = record.pixels()
    h, w = im.shape[:2]
    scale = min(1, 4096 / max(w, h), max(320 / min(w, h), 1600 / max(w, h)))
    if scale < 1:
        im = cv2.resize(
            im,
            (int(w * scale + 0.5), int(h * scale + 0.5)),
            interpolation=cv2.INTER_AREA,
        )
    return im


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    tmp.replace(path)


def detector_files(name):
    if name in INTERNAL:
        return [ROOT / f for f in INTERNAL[name]]
    from reference import FILES

    return [MODELS / f for f in FILES[name]]


def directory(name, key):
    return WORK / "predictions" / name / ("coco" if key == "rem" else key)


def results(name, key):
    folder = directory(name, key)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["digest"] != digest(*detector_files(name)):
        raise ValueError("Prediction cache belongs to another build")
    for cache, hashval in meta["parts"].items():
        path = folder / cache
        if digest(path) != hashval:
            raise ValueError("Changed predictions: " + cache)
        with np.load(path, allow_pickle=False) as p:
            counts = p["counts"]
            assert counts.sum() == len(p["boxes"])
            groups = np.split(p["boxes"], np.cumsum(counts)[:-1])
            for img_id, boxes in zip(p["ids"], groups, strict=True):
                yield str(img_id), boxes


def wasm_factory(name):
    import wasmtime as wm
    from test_c import Wasm, c100_rows, pin_rows
    from eval_wasm import Runner

    files = detector_files(name)
    engine = wm.Engine()
    module = wm.Module.from_file(engine, str(files[-1]))
    assert not module.imports
    if name in MINI:
        labels = np.tile(VOC_TO_COCO.astype("f"), 3 if name in MULTIPLE else 1)
        fixed = RASTERS.get(name)

        def create():
            inst = Wasm(wm, engine, module)

            def predict(bgr):
                rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
                if fixed:
                    rgba = cv2.resize(rgba, fixed, interpolation=cv2.INTER_AREA)
                h, w = rgba.shape[:2]
                raw = inst.run(rgba, bool(fixed), len(labels), name)
                if name == "c100":
                    raw = c100_rows(raw)
                elif name == "pin":
                    raw = pin_rows(raw)
                boxes = np.column_stack((raw[:, :4], labels, raw[:, 4]))
                # The public mini C evaluation treats zero-response slots
                # as absent, including flat patches in the contrast models.
                boxes = boxes[boxes[:, 5] > 0]
                boxes[:, :4] *= [bgr.shape[1] / w, bgr.shape[0] / h] * 2
                # Byte, Trit and Lite do their own sampling on a raster of
                # max(320, width) by max(320, height), as in web/runtime.js.
                side = min(w, h) if fixed else max(320, min(w, h))
                return boxes[np.argsort(-boxes[:, 5], kind="stable")], None, side

            return predict

        return create
    params = files[0].read_bytes()

    def create():
        runner = Runner(
            engine, module, params, COCO_NAMES if name == "coco80" else VOC_NAMES
        )

        def predict(bgr):
            boxes, dims = runner.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA), 3)
            if name != "coco80":
                boxes[:, 4] = VOC_TO_COCO[boxes[:, 4].astype(int)]
            return boxes, None, min(map(min, dims))

        return predict

    return create


def factory(name):
    if name in INTERNAL:
        return wasm_factory(name)
    from reference import neural_factory

    return neural_factory(name)
