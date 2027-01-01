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
    for filename in ("index.html", "summary.csv", "classes.csv", "results.json"):
        key = "benchmarks/" + filename
        assert digest("reports/" + key) == assets[key]["sha256"], key
        assert key not in deployed["initial_simd_files"]
    assert not any(
        path.endswith((".onnx", ".param")) or "ort-wasm" in path for path in assets
    )
    compare = load("benchmarks/results.json")
    assert not compare["partial"] and len(compare["rows"]) == 1253
    assert (
        compare["models"]["duo"]["mask_cost"]["bytes"]
        == table["segmentation"]["duomask"]["wasm_with_parameters"]
    )
    assert "benchmarks/HeurSwiftBox-Benchmarks.zip" in assets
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
    gallery = ROOT / "examples/gallery"
    photos = json.loads((gallery / "photos.json").read_bytes())
    assert photos[0]["id"] == "cyclist" and len(photos) == 16
    for key in ["thumbs", *(photo["id"] for photo in photos[1:])]:
        name = f"samples/{key}.webp"
        assert assets[name]["sha256"] == digest(gallery / f"{key}.webp")
        assert (name in deployed["initial_simd_files"]) == (key == "thumbs")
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
        small["split"] == "test" and small["n"] == 4952 and len(small["models"]) == 13
    )

    def embedded(path):
        f = ROOT / path
        assert base64.b64encode(f.read_bytes()) in offline, path

    for suffix in ("c", "wasm"):
        embedded(f"mask/release/swiftmask.{suffix}")
    assert "swiftmask.wasm" not in deployed["initial_simd_files"]
    mask = table["segmentation"]["swiftmask"]
    assert mask["source_with_parameters"] < 1000
    both = table["segmentation"]["duomask"]
    assert both["external_parameter_bytes"] == 0 and both["standalone_page"] < 20000
    assert (
        max(
            both[k]
            for k in (
                "source_with_parameters",
                "wasm_with_parameters",
                "scalar_wasm_with_parameters",
            )
        )
        < 10000
    )
    duo = small["models"]["duo"]
    assert duo["verified_combined_wasm"]
    assert duo["combined_sha256"] == {
        "duomask.c": both["source_sha256"],
        "duomask.wasm": both["wasm_sha256"],
        "duomask-scalar.wasm": both["scalar_wasm_sha256"],
    }
    for name in duo["combined_sha256"]:
        embedded(f"mask/release/{name}")
    embedded("tiny/duo.html")
    for name in ("s10", "duo"):
        compact = table["detectors"][name]
        record = small["models"][name]
        assert (
            max(
                compact[k]
                for k in (
                    "source_with_parameters",
                    "wasm_with_parameters",
                    "scalar_wasm_with_parameters",
                )
            )
            < 10000
        )
        assert compact["external_parameter_bytes"] == 0
        assert (
            compact["source_sha256"]
            == verified[name]["release_sha256"]
            == verified[name]["rebuilt_sha256"]
        )
        assert compact["wasm_sha256"] == verified[name]["wasm_sha256"]
        assert record["verified_scalar_wasm"]
        assert record["size_scalar_wasm"] == compact["scalar_wasm_with_parameters"]
        assert (
            record["scalar_wasm_sha256"]
            == compact["scalar_wasm_sha256"]
            == verified[name]["scalar_wasm_sha256"]
        )
        assert compact["scratch_buffer_bytes"] == record["workspace_bytes"]
        assert compact["wasm_table_bytes"] < compact["embedded_table_bytes"]
        assert (
            load(f"mini/{name}-overlap.json")["model_then_wasm_sha256"]
            == compact["wasm_sha256"]
        )
        assert (
            load(f"development/{name}-dev.json")["models"][name]["source_sha256"]
            == compact["source_sha256"]
        )
        latency = load(f"web/{name}-latency.json")
        expected = (both, both) if name == "duo" else (compact, mask)
        assert [r["wasm_sha256"] for r in latency["rows"]] == [
            z["wasm_sha256"] for z in expected
        ]
        assert latency["unique_wasm_bytes"] == sum(
            n["wasm_with_parameters"] for n in ((both,) if name == "duo" else expected)
        )
    embedded("mini/release/s10-scalar.wasm")
    mini_paired = load("mini/paired.json")
    assert mini_paired["draws"] == 1000 and mini_paired["images"] == 4952
    for name in ("weave", "duo", "s10"):
        audit = load(f"mini/audit-{name}.json")
        result = small["models"][name]
        assert result["max_absolute_error"] == 0 and result["input"].endswith(" RGBA")
        assert result["wasm_sha256"] == table["detectors"][name]["wasm_sha256"]
        assert result["source_sha256"] == table["detectors"][name]["source_sha256"]
        checked = mini_paired["releases"][name]
        assert checked["model_then_wasm_sha256"] == result["wasm_sha256"]
        assert abs(checked["map07"]["estimate"] - result["ranking"]["map07"]) < 1e-10
        assert audit["max_ap_error"] < 1e-10 and audit["images"] == 4952
        assert audit["tp"] == sum(result["operating_point"]["tp"])
        if name in ("s10", "duo"):
            dev = load(f"development/{name}-dev.json")["models"][name]
            web_audit = load(f"mini/audit-web-{name}.json")
            assert web_audit["threshold"] == result["web_threshold"]
            assert web_audit["tp"] == sum(result["web_point"]["tp"])
            assert web_audit["fp"] == sum(result["web_point"]["fp"])
            assert (
                dev["best_f08_threshold"]
                == result["web_threshold"]
                == dev["web_threshold"]
            )
            point = result["threshold_counts"][round(result["web_threshold"] * 100) - 5]
            assert point[1:] == [sum(result["web_point"][z]) for z in ("tp", "fp")]
    before = load("mini/history.json")["v11"]["s10"]
    assert (
        before["wasm_sha256"]
        == mini_paired["releases"]["v11"]["model_then_wasm_sha256"]
    )
    ablation = load("development/s10-ablation.json")
    reference = load("development/s10-dev.json")["models"]["s10"]
    assert ablation["source_sha256"] == reference["source_sha256"]
    assert ablation["images"] == reference["images"] == 2510
    assert [(len(r["widths"]), r["side_corrections"]) for r in ablation["rows"]] == [
        (4, False),
        (4, True),
        (5, False),
        (5, True),
    ]
    shipped = ablation["rows"][-1]
    assert abs(shipped["map07"] - reference["ranking"]["map07"]) < 1e-10
    assert abs(shipped["map07_at_75"] - reference["ranking_iou75"]["map07"]) < 1e-10
    interleaved = load("web/compact-interleaved.json")
    assert interleaved["width"] == 512 and interleaved["height"] == 384
    assert interleaved["loops"] == 512 and interleaved["photos"] == 128
    assert len(interleaved["rows"]) == 6
    programs = {"previous": before, "s10": table["detectors"]["s10"], "duo": both}
    for row in interleaved["rows"]:
        program = programs[row["program"]]
        if row["mode"] == "top-1 crop" and row["program"] != "duo":
            program = mask
        assert row["wasm_sha256"] == program["wasm_sha256"]
        assert row["calls"] == 512 and 0 < row["p50_ms"] <= row["p95_ms"]
    for key, tag in (
        ("swiftbox", "auto"),
        ("s10", "s10"),
        ("duo", "duo"),
        ("weave", "weave"),
    ):
        voc = load(f"masks/voc07-test-{tag}.json")
        coco = load(f"masks/coco-val-{tag}.json")
        boxes = load(f"coco/web-shared-{key}.json")
        assert voc["images"] == 210 and voc["instances"] == 607
        assert (
            (both if key == "duo" else mask)["wasm_sha256"]
            == voc["mask_sha256"]
            == coco["mask_sha256"]
        )
        assert voc["mask"]["map07"] > voc["filled_box"]["map07"]
        assert coco["mask"]["metrics"]["AP50"] > coco["filled_box"]["metrics"]["AP50"]
        assert coco["images"] == boxes["images"] == 5000
        assert (
            coco["detections"] == boxes["num_detections"]
            and coco["category_ids"] == boxes["category_ids"]
        )
        if key == "swiftbox":
            det = load("web/swiftbox-quality.json")
            web_digest = det["build_hash"]
        else:
            det = small["models"][key]
            web_digest = (both if key == "duo" else det)["wasm_sha256"]
        assert voc["prediction_sha256"] == det["prediction_sha256"]
        assert boxes["build_hash"] == coco["build_hash"] == web_digest
        assert (
            min(
                voc["min_processed_side"],
                coco["min_processed_side"],
                boxes["min_processed_side"],
            )
            >= 320
        )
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
            if key != "duo":  # Offline Duo contains d and m in a single module.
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
