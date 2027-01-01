"""Optional, explicitly selected evaluation inputs. Verify before extracting.

See README.md for terms and disk usage. To use an existing download, place
the archive under SB_DATA or SB_REFERENCES with its listed filename.
"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
DATA = Path(os.getenv("SB_DATA", HERE.parent / "data"))
REF = Path(os.getenv("SB_REFERENCES", DATA / "references"))
RAW = "https://raw.githubusercontent.com/"
HF = "https://huggingface.co/"
OI = "https://storage.googleapis.com/openimages/"
CVDF = "https://open-images-dataset.s3.amazonaws.com/tar/"
PET = "https://thor.robots.ox.ac.uk/datasets/pets/"
VOC = "https://data.pjreddie.com/files/"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
V2 = (
    RAW
    + "dog-qiuqiu/Yolo-FastestV2/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d/sample/ncnn/model/"
)
DRONE = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ODINW = HF + "GLIPModel/GLIP/resolve/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/odinw_35/"
HUMAN = (
    HF + "datasets/Funtion/CrowdHuman/resolve/636b0dc73047458406c762aeb445cd75cee85b51/"
)
NYU = "https://horatio.cs.nyu.edu/mit/silberman/"
CALTECH = "https://data.caltech.edu/records/"
PEOPLE = "0b285c6e3077b71cddd0d994c3185024ed8cac68"
SOURCES = {
    "references": {
        "FastestDet.onnx": RAW
        + "dog-qiuqiu/FastestDet/50473cd155cb088aa4a99e64ff6a4b3c24fa07e1/example/onnx-runtime/FastestDet.onnx",
        "v1int8.onnx": HF
        + "Thefalley/yolo-fastest-1.1-320-int8-qop/resolve/b95d5aaa45d3a7cb272ee49260583bea753e174d/yolo-fastest-1.1-320_int8_qop.onnx",
        "yolo-fastestv2-opt.param": V2 + "yolo-fastestv2-opt.param",
        "yolo-fastestv2-opt.bin": V2 + "yolo-fastestv2-opt.bin",
        "yolov5n-seg.onnx": HF
        + "mobilint/YOLOv5n-seg/resolve/bf448a62a767e7b2d00cf6ca5155b9cf579aef0d/yolov5n-seg.onnx",
        "yolo11n-seg.onnx": HF
        + "unileon-robotics/YOLO11-ONNX/resolve/0e2a3f195ae62a25bc038ee9665b8e4ac5b98793/dynamic/yolo11n-seg.onnx",
    },
    "voc": {
        f"VOC{s}_06-Nov-2007.tar": VOC + f"VOC{s}_06-Nov-2007.tar"
        for s in ("test", "trainval")
    },
    "coco": {
        "annotations_trainval2017.zip": COCO
        + "annotations/annotations_trainval2017.zip",
        "val2017.zip": COCO + "zips/val2017.zip",
    },
    "rem": {
        "instances_valrem.json.zip": HF
        + "datasets/kdexd/coco-rem/resolve/87e991af381412ae4b6fff5f017172d9fd206813/instances_valrem.json.zip"
    },
    "ood": {"ood_coco.zip": "gdrive:1aBfIJN0zo_i80Hv4p7Ch7M8pRzO37qbq"},
    "penn": {
        "PennFudanPed.zip": "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
    },
    "pets": {
        "pets/" + x + ".tar.gz": PET + x + ".tar.gz" for x in ("annotations", "images")
    },
    "art": {
        "clipart.zip": "gdrive:1LvxwCOfUa-OklIvBJhB8zJlochjJiPFS",
        "watercolor.zip": "gdrive:1fa2L6oaPSjZ1_WqlTmIp6i2RbdR2y1Pw",
        "comic.zip": "gdrive:1bZtVWcxxFrijE_ALvNPjH1MXIKio6BIr",
    },
    "night": {
        "night.zip": "gdrive:1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx",
        "night_truth.zip": "gdrive:1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i",
        "night/Groundtruth/imageclasslist.txt": RAW
        + "cs-chan/Exclusively-Dark-Image-Dataset/55d099ca7e54a164b0e249f3d11bae60f24b173b/Groundtruth/imageclasslist.txt",
    },
    "drone": {
        f"VisDrone2019-DET-{s}.zip": DRONE + f"VisDrone2019-DET-{s}.zip"
        for s in ("val", "test-dev")
    },
    "kitti": {
        "data_semantics.zip": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_semantics.zip"
    },
    "ade": {
        "ADEChallengeData2016.zip": "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
    },
    "dawn": {
        f"dawn/{k}.zip": f"https://data.mendeley.com/datasets/766ygrbt8y/3/files/{uid}/{k}.zip?dl=1"
        for k, uid in (
            ("Fog", "c286e791-88c9-4bec-b43d-2ed276dd11ba"),
            ("Rain", "7b37087a-db6b-4ce9-8ec4-ee64f963f073"),
            ("Sand", "51071d4d-5505-4e0e-acf7-495bc3606b02"),
            ("Snow", "d5abcff0-484f-49c9-b9f7-bf36c3b325a2"),
        )
    },
    "odinw": {
        f"odinw/{k}.zip": f"{ODINW}{k}.zip"
        for k in ("AerialMaritimeDrone", "thermalDogsAndPeople", "VehiclesOpenImages")
    },
    "peopleart": {
        "people-art.zip": f"https://codeload.github.com/BathVisArtData/PeopleArt/zip/{PEOPLE}"
    },
    "crowd": {
        f"crowd/{k}": HUMAN + k for k in ("CrowdHuman_val.zip", "annotation_val.odgt")
    },
    "cub": {
        "birds/CUB_200_2011.tar.gz": CALTECH
        + "65de6-vp158/files/CUB_200_2011.tgz?download=1",
        "birds/segmentations.tar.gz": CALTECH
        + "w9d68-gec53/files/segmentations.tgz?download=1",
    },
    "nyu": {
        "nyu/splits.mat": NYU + "indoor_seg_sup/splits.mat",
        "nyu/nyu_depth_v2_labeled.mat": NYU + "nyu_depth_v2/nyu_depth_v2_labeled.mat",
    },
    "mots": {"mots/MOTS.zip": "https://motchallenge.net/data/MOTS.zip"},
    "oid": {
        "openimages/validation.tar.gz": CVDF + "validation.tar.gz",
        "openimages/validation-annotations-bbox.csv": OI
        + "v5/validation-annotations-bbox.csv",
        "openimages/validation-annotations-human-imagelabels-boxable.csv": OI
        + "v5/validation-annotations-human-imagelabels-boxable.csv",
        "openimages/oidv7-class-descriptions-boxable.csv": OI
        + "v7/oidv7-class-descriptions-boxable.csv",
        "openimages/bbox_labels_600_hierarchy.json": OI
        + "2018_04/bbox_labels_600_hierarchy.json",
        "openimages/validation-images-with-rotation.csv": OI
        + "2018_04/validation/validation-images-with-rotation.csv",
        "openimages/validation-annotations-object-segmentation.csv": OI
        + "v5/validation-annotations-object-segmentation.csv",
        **{
            f"openimages/validation-masks-{s}.zip": OI
            + f"v5/validation-masks/validation-masks-{s}.zip"
            for s in "0123456789abcdef"
        },
    },
}


def checksums():
    expected = {}
    for name in ("models", "datasets"):
        for line in (HERE / f"{name}.sha256").read_text().splitlines():
            sha, file = line.split(maxsplit=1)
            expected[file] = sha
    return expected


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def download(url, path, expected):
    if path.exists():
        check(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if url.startswith("gdrive:"):
        subprocess.run(["gdown", url.split(":", 1)[1], "-O", str(tmp)], check=True)
    else:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
    check(tmp, expected)
    tmp.replace(path)


def unpack(path):
    if path.name == "val2017.zip":
        return
    if path.name == "nyu_depth_v2_labeled.mat":
        from indoor import extract

        extract(path)
        return
    if path.suffix in (".gz", ".tar"):
        with tarfile.open(path) as tf:
            tf.extractall(path.parent, filter="data")
        return
    if path.suffix != ".zip":
        return
    target = {
        "instances_valrem.json.zip": "rem",
        "data_semantics.zip": "kitti",
        "night.zip": "dark",
        "night_truth.zip": "darkgt",
    }.get(path.name, "")
    if path.name.startswith("validation-masks-"):
        target = "masks"
    with zipfile.ZipFile(path) as z:
        chosen = None
        if path.parent.name == "odinw":
            chosen = [n for n in z.namelist() if "/test/" in n and "/large/" not in n]
        if path.name == "people-art.zip":
            base = f"PeopleArt-{PEOPLE}/"
            test = base + "Annotations/person_test.txt"
            chosen = [test]
            for line in z.read(test).decode().splitlines():
                name, flag = line.rsplit(maxsplit=1)
                if not name.startswith("photo/"):
                    chosen.append(base + "JPEGImages/" + name)
                    if flag == "1":
                        chosen.append(base + "Annotations/" + name + ".xml")
        if path.name == "MOTS.zip":
            chosen = [
                n for n in z.namelist() if "/train/" in n or n.startswith("train/")
            ]
        if path.name == "annotations_trainval2017.zip":
            chosen = ["annotations/instances_val2017.json"]
        if path.name == "data_semantics.zip":
            chosen = [n for n in z.namelist() if n.startswith("training/")]
        if path.name == "ADEChallengeData2016.zip":
            chosen = [
                n
                for n in z.namelist()
                if "/validation/" in n or n.endswith("/objectInfo150.txt")
            ]
        if path.name in ("comic.zip", "clipart.zip", "watercolor.zip"):
            test = path.stem + "/ImageSets/Main/test.txt"
            ids = z.read(test).decode().split()
            chosen = [test] + [
                f"{path.stem}/{folder}/{i}.{ext}"
                for i in ids
                for folder, ext in (("JPEGImages", "jpg"), ("Annotations", "xml"))
            ]
        z.extractall(path.parent / target, members=chosen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=[*SOURCES, "all"])
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--list", action="store_true", help="print links only")
    args = p.parse_args()
    expected = checksums()
    for group in SOURCES if "all" in args.groups else args.groups:
        for name, url in SOURCES[group].items():
            path = (REF if group == "references" else DATA) / name
            if args.list:
                print(group, name, url)
            elif args.check_only:
                check(path, expected[name])
            else:
                download(url, path, expected[name])
                unpack(path)
            if not args.list:
                print("OK", name, flush=True)
