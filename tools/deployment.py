"""Record files from the published swiftbox directory in a gh-pages checkout."""

import argparse
import hashlib
import json
from pathlib import Path

INITIAL = [
    "index.html",
    "app.js",
    "theme.css",
    "cyclist.webp",
    "samples/thumbs.webp",
    "swiftbox.wasm",
    "swiftbox.sbx",
]


def manifest(root, site, pages):
    assets = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            content = path.read_bytes()
            assets[path.relative_to(root).as_posix()] = {
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
    return {
        "url": "https://www.soar-lab.org/swiftbox/",
        "site_commit": site,
        "pages_commit": pages,
        "scope": "Actual Jekyll output, before transport compression, excluding request headers. Inputs and runtime memory measured separately.",
        "initial_simd_files": INITIAL,
        "initial_simd_bytes": sum(assets[name]["bytes"] for name in INITIAL),
        "assets": assets,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("site_commit")
    ap.add_argument("pages_commit")
    a = ap.parse_args()
    print(json.dumps(manifest(a.root, a.site_commit, a.pages_commit), indent=2))
