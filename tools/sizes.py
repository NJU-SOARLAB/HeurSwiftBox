"""Account for all detector bytes. Files are counted before HTTP transfer encoding."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NATIVE = {
    "swiftbox": "swiftbox",
    "pocket": "swiftbox-mini",
    "nano": "swiftbox-nano",
    "coco80": "swiftbox-80",
}


def read(path):
    return (ROOT / path).read_bytes()


def size(path):
    return (ROOT / path).stat().st_size


def digest(*paths):
    return hashlib.sha256(b"".join(read(p) for p in paths)).hexdigest()


def sizes():
    items = {}
    for c in sorted(
        (ROOT / "mini/release").glob("*.c"), key=lambda p: p.stat().st_size
    ):
        name = c.stem
        strings = re.findall(rb'"(?:\\.|[^"\\])*"', c.read_bytes())
        assert len(strings) == 1, name
        literal = ast.literal_eval("b" + strings[0].decode("ascii"))
        wasm = c.with_suffix(".wasm")
        row = {
            "classes": 20,
            "embedded_table_bytes": len(literal),
            "external_parameter_bytes": 0,
            "source_language": "C",
            "source_with_parameters": size(c),
            "wasm_with_parameters": size(wasm),
            "wasm_sha256": digest(wasm),
        }
        if (ROOT / "tiny" / (name + ".html")).exists():
            row["standalone_page"] = size(f"tiny/{name}.html")
        if (ROOT / "mini" / name / "detector.S").exists():
            row["assembly_source"] = size(f"mini/{name}/detector.S")
            row["x86_64_text_with_parameters"] = size(f"build/mini/{name}-x64.bin")
            row["x86_64_shared_object"] = size(f"build/mini/{name}-x64.so")
        items[name] = row
    for name, exe in NATIVE.items():
        base = "swiftbox80" if name == "coco80" else "swiftbox"
        path = f"models/{name}.sbx"
        binary = f"build/{base}.wasm"
        params = size(path)
        source = size(f"portable/{base}.cpp")
        wasm = size(binary)
        items[name] = {
            "classes": 80 if name == "coco80" else 20,
            "external_parameter_bytes": params,
            "source_language": "C++17",
            "source_only": source,
            "source_with_parameters": source + params,
            "wasm_only": wasm,
            "wasm_with_parameters": wasm + params,
            "scalar_wasm_with_parameters": size(f"build/{base}-scalar.wasm") + params,
            "model_then_wasm_sha256": digest(path, binary),
            "linux_x86_64_cli_with_parameters": size(f"build/{exe}"),
            "linux_x86_64_shared_object_with_parameters": size(f"build/lib{base}.so")
            + params,
        }
    return {
        "unit": "B",
        "scope": "File lengths. C and C++ include inference, all fitted data and decoding of boxes. Excludes image codecs, platform, UI and language runtime unless counting a full page or CLI. The table inside a C string is a subset of the source, not a separate file.",
        "offline_page_all_detectors": size("SwiftBox.html"),
        "segmentation": {
            "swiftmask": {
                "source_language": "C",
                "source_with_parameters": size("mask/release/swiftmask.c"),
                "source_sha256": digest("mask/release/swiftmask.c"),
                "wasm_with_parameters": size("mask/release/swiftmask.wasm"),
                "wasm_sha256": digest("mask/release/swiftmask.wasm"),
                "external_parameter_bytes": 0,
            }
        },
        "detectors": items,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="Compare with reports/sizes.json"
    )
    ap.add_argument("--save", type=Path, help="Output JSON file")
    args = ap.parse_args()
    result = sizes()
    if args.check:
        expected = json.loads(read("reports/sizes.json"))
        if expected != result:
            raise SystemExit(
                "Byte counts or digests differ. Check the build and reports."
            )
        measured = json.loads(read("reports/web/swiftbox-quality.json"))
        if (
            measured["build_hash"]
            != result["detectors"]["swiftbox"]["model_then_wasm_sha256"]
        ):
            raise SystemExit("Browser metrics belong to a different model or engine.")
        print(
            "Verified",
            len(result["detectors"]),
            "detectors and the Wasm benchmark digest.",
        )
    data = json.dumps(result, indent=2) + "\n"
    if args.save:
        args.save.write_text(data, encoding="utf-8")
    elif not args.check:
        print(data, end="")
