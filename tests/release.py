"""Confirm that all reported sizes, model IDs and scores refer to this release.

Runs offline with the Python standard library. Also checks that the single HTML
file contains the actual binary kernels and parameters.
"""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from sizes import sizes, comparable


def load(file):
    return json.loads((ROOT / "reports" / file).read_bytes())


def digest(*files):
    return sha256(b"".join((ROOT / file).read_bytes() for file in files)).hexdigest()


def manifests():
    for group, name in (("mini", "programs"), ("coco", "model"), ("voc", "models")):
        for row in (
            (ROOT / "reports" / group / f"{name}.sha256").read_text().splitlines()
        ):
            key, file = row.split()
            assert key == digest(file), file


def check(portable=False):
    manifests()
    table = load("sizes.json")
    assert comparable(table, portable) == sizes(portable)
    deployed = load("deployment.json")
    assets = deployed["assets"]
    assert deployed["initial_simd_bytes"] == sum(
        assets[x]["bytes"] for x in deployed["initial_simd_files"]
    )
    for path in [
        *ROOT.glob("mini/release/*.c"),
        *ROOT.glob("mini/release/*.wasm"),
        *ROOT.glob("mask/release/*"),
        *ROOT.glob("portable/*.cpp"),
        *ROOT.glob("models/*.sbx"),
        *ROOT.glob("build/*.wasm"),
        *ROOT.glob("build/mini/*-x64.bin"),
        *ROOT.glob("tiny/*.html"),
        ROOT / "examples/cyclist.webp",
    ]:
        assert digest(path) == assets[path.name]["sha256"], path
    assert digest("reports/cyclist.jpg") == assets["detected.jpg"]["sha256"]
    for key in ("pin", "seed"):
        assert digest(f"mini/{key}/detector.S") == assets[key + ".S"]["sha256"]
    verified = load("development/rebuild.json")
    for name, stamps in verified["models"].items():
        assert (
            digest(f"models/{name}.sbx")
            == stamps["release_sha256"]
            == stamps["rebuilt_sha256"]
        )
    assert digest("mini/release/c100.c") == verified["c100"]["rebuilt_sha256"]
    offline = (ROOT / "SwiftBox.html").read_bytes()
    small = load("mini/eval.json")
    assert (
        small["split"] == "test" and small["n"] == 4952 and len(small["models"]) == 12
    )

    def embedded(path):
        f = ROOT / path
        assert base64.b64encode(f.read_bytes()) in offline, path

    for suffix in ("c", "wasm"):
        embedded(f"mask/release/swiftmask.{suffix}")
    assert "swiftmask.wasm" not in deployed["initial_simd_files"]
    mask = table["segmentation"]["swiftmask"]
    assert mask["source_with_parameters"] < 1000
    compact = table["detectors"]["s10"]
    assert (
        max(compact["source_with_parameters"], compact["wasm_with_parameters"]) < 10000
    )
    assert compact["external_parameter_bytes"] == 0
    assert (
        compact["source_sha256"]
        == verified["s10"]["release_sha256"]
        == verified["s10"]["rebuilt_sha256"]
    )
    assert compact["wasm_sha256"] == verified["s10"]["wasm_sha256"]
    assert compact["scratch_buffer_bytes"] == small["models"]["s10"]["workspace_bytes"]
    assert compact["wasm_table_bytes"] < compact["embedded_table_bytes"]
    mini_paired = load("mini/paired.json")
    assert mini_paired["draws"] == 1000 and mini_paired["images"] == 4952
    for name in ("weave", "s10"):
        audit = load(f"mini/audit-{name}.json")
        result = small["models"][name]
        assert result["max_absolute_error"] == 0 and result["input"].endswith(" RGBA")
        assert result["wasm_sha256"] == table["detectors"][name]["wasm_sha256"]
        assert result["source_sha256"] == table["detectors"][name]["source_sha256"]
        checked = mini_paired["releases"][name]
        assert checked["model_then_wasm_sha256"] == result["wasm_sha256"]
        assert abs(checked["map07"]["estimate"] - result["ranking"]["map07"]) < 1e-10
        assert audit["max_ap_error"] < 1e-10 and audit["images"] == 4952
        assert audit["tp"] == sum(result["web_point"]["tp"])
    assert (
        load("mini/s10-overlap.json")["model_then_wasm_sha256"]
        == compact["wasm_sha256"]
    )
    assert (
        load("development/s10-dev.json")["models"]["s10"]["source_sha256"]
        == compact["source_sha256"]
    )
    for key, tag in (("swiftbox", "auto"), ("s10", "s10")):
        voc = load(f"masks/voc07-test-{tag}.json")
        coco = load(f"masks/coco-val-{tag}.json")
        boxes = load(f"coco/web-shared-{key}.json")
        assert voc["images"] == 210 and voc["instances"] == 607
        assert mask["wasm_sha256"] == voc["mask_sha256"] == coco["mask_sha256"]
        assert voc["mask"]["map07"] > voc["filled_box"]["map07"]
        assert coco["mask"]["metrics"]["AP50"] > coco["filled_box"]["metrics"]["AP50"]
        assert coco["images"] == boxes["images"] == 5000
        assert (
            coco["detections"] == boxes["num_detections"]
            and coco["category_ids"] == boxes["category_ids"]
        )
        det = (
            small["models"]["s10"]
            if key == "s10"
            else load("web/swiftbox-quality.json")
        )
        assert voc["prediction_sha256"] == det["prediction_sha256"]
        assert (
            boxes["build_hash"]
            == coco["build_hash"]
            == (compact["wasm_sha256"] if key == "s10" else det["build_hash"])
        )
        assert (
            min(
                voc["min_processed_side"],
                coco["min_processed_side"],
                boxes["min_processed_side"],
            )
            >= 320
        )
    compact_time = load("web/s10-latency.json")
    assert [r["wasm_sha256"] for r in compact_time["rows"]] == [
        compact["wasm_sha256"],
        mask["wasm_sha256"],
    ]
    for split, images, objects in (("voc07-test", 210, 607), ("voc12-val", 1128, 2504)):
        for method in ("prompt", "generic"):
            row = load(f"masks/{split}-{method}.json")
            assert row["images"] == images and row["instances"] == objects
            assert row["mask_sha256"] == mask["wasm_sha256"]
            assert row["mean_iou"] > row["box_mean_iou"]

    for key, row in table["detectors"].items():
        if key in small["models"]:
            metric = small["models"][key]
            assert metric["size_c"] == row["source_with_parameters"]
            assert metric["size_wasm"] == row["wasm_with_parameters"]
            assert metric["verified_wasm"] and metric["max_absolute_error"] <= 1.0e-4
            embedded(f"mini/release/{key}.c")
            embedded(f"mini/release/{key}.wasm")
            if "standalone_page" in row:
                embedded(f"tiny/{key}.html")
            if "size_x64" in metric:
                assert (
                    metric["verified_x64"]
                    and metric["size_x64"] == row["x86_64_text_with_parameters"]
                )
        else:
            model = f"models/{key}.sbx"
            base = "swiftbox80" if key == "coco80" else "swiftbox"
            assert (ROOT / model).read_bytes()[:4] == b"SBX8"
            assert digest(model, f"build/{base}.wasm") == row["model_then_wasm_sha256"]
            embedded(model)
            embedded(f"portable/{base}.cpp")
            embedded(f"build/{base}.wasm")
            # The offline HTML is the SIMD build. Only the website offers a
            # second, on-demand binary for browsers that lack SIMD.
            scalar = ROOT / f"build/{base}-scalar.wasm"
            assert scalar.read_bytes()[:4] == b"\0asm"
            assert row["scalar_wasm_with_parameters"] == (
                scalar.stat().st_size + (ROOT / model).stat().st_size
            )
            if key != "coco80":
                for mode in ("fast", "balanced", "detail", "quality"):
                    d = load(f"voc/{key}-{mode}.json")
                    assert d["images"] == 4952 and d["min_processed_side"] >= 320
                    assert (
                        d["preset"] == mode
                        and d["split"] == "test"
                        and d["model"] == f"{key}.sbx"
                    )
    for label in [
        "web/swiftbox-quality",
        "coco/web-shared-swiftbox",
        "coco/web-coco80",
        "coco/web-shared-coco80",
    ]:
        d = load(label + ".json")
        assert d["build_hash"] == digest("models/" + d["model"], "build/" + d["wasm"])
        assert d["images"] == (4952 if label.startswith("web/") else 5000)
        assert (
            d["preset"] == "quality"
            and d["passes"] == [18]
            and d["min_processed_side"] >= 320
        )
    for k in ["swiftbox", "coco80"]:
        assert load(f"coco/shared-{k}.json")["model_sha256"] == digest(
            f"models/{k}.sbx"
        )
    for mode in ("fast", "balanced", "detail", "quality"):
        a = load(f"coco/{mode}.json")
        assert (
            a["preset"] == mode
            and len(a["per_class_ap50"]) == 80
            and a["images"] == 5000
        )
    z = load("web/swiftbox-quality.json")
    a = load("web/audit-quality.json")
    assert abs(a["map07"] - z["ranking"]["map07"]) < 1e-10
    assert a["non_difficult"] == 12032 and a["max_ap_error"] < 1.0e-10
    assert z["threshold"] == 0.4 and z["operating_point"] == z["at_040"]
    assert z["threshold_counts"][35] == [40, a["tp"], a["fp"]]
    assert sum(r["hits"] for r in a["by_size"].values()) == a["tp"]
    tag = z["build_hash"]
    history = load("web/history.json")
    latest = history[-1]
    assert (
        latest["model_then_wasm_sha256"]
        == tag
        == load("web/overlap.json")["model_then_wasm_sha256"]
    )
    assert abs(latest["map07"] - a["map07"]) < 1.0e-10
    for item in history:
        y = load("web/paired.json")["releases"][item["release"]]
        assert y["model_then_wasm_sha256"] == item["model_then_wasm_sha256"]
    for key in ["source_with_parameters", "wasm_with_parameters"]:
        assert latest[key] == table["detectors"]["swiftbox"][key]
    tiny = load("mini/c100-shuffle.json")
    assert tiny["source_sha256"] == digest("mini/release/c100.c")
    assert tiny["draws"] == 1000 and tiny["images"] == 4952
    code = re.search(rb"```c\n([^\n]+)\n```", (ROOT / "docs/method.md").read_bytes())[1]
    assert len(code) == 100 and code == (ROOT / "mini/release/c100.c").read_bytes()
    for row in load("latency.json")["rows"]:
        assert digest("models/" + row["model"]) == row["model_sha256"]
    v = load("web/latency.json")
    assert v["model_sha256"] == digest("models/swiftbox.sbx")
    for row in v["rows"]:
        name = "swiftbox" if row["kernel"] == "current" else "swiftbox-scalar"
        assert row["wasm_sha256"] == digest("build/" + name + ".wasm")
    for row in load("mini/latency.json")["rows"]:
        n = row["name"]
        source = f"build/mini/{n}.bin" if n.endswith("-x64") else f"mini/release/{n}.c"
        assert row["source_sha256"] == digest(source)
    for stream in load("web/memory.json")["results"]:
        assert len(set(stream["linear_memory_by_round"])) == 1
    assert load("development/transfer.json")["model_comparisons"]["released"][
        "model_sha256"
    ] == digest("models/swiftbox.sbx")
    print(
        f"Verified {len(table['detectors'])} detectors, SwiftMask, source, Wasm, "
        "offline page and benchmark identities."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--portable", action="store_true", help="Exclude untracked Linux binaries"
    )
    check(p.parse_args().portable)
