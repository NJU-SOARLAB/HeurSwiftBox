"""Produce the portable page. No network imports or external media."""

from pathlib import Path
import subprocess, os, base64, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "python"))
from swiftbox_mini import default_threshold


def make(key):
    program = ROOT / ("mask/release/duomask" if key == "duo" else f"mini/release/{key}")
    # Embed one compatible module so even a browser without SIMD can use
    # the camera offline without fetching a fallback.
    suffix = "-scalar.wasm" if key in ("s10", "duo") else ".wasm"
    raw = program.with_name(program.name + suffix).read_bytes()
    c = program.with_suffix(".c").read_bytes()
    w, h = (512, 512) if key == "pin" else (512 if key == "c100" else 576, 320)
    if key in ("s10", "duo"):
        w, h = 512, 384
    size = 4 * w * h
    work = 4194304 if key in ("s10", "duo") else 0
    js = (HERE / "tiny.js").read_text()
    if work:
        js = js.replace(
            "e.d(base,base+@BYTES@);", "e.d(base,base+@BYTES@,base+@BYTES@+1200);"
        )
    for token, value in {
        "WIDTH": w,
        "HEIGHT": h,
        "BYTES": size,
        "PAGES": (size + 1200 + work + 65535) // 65536,
        "WASM": base64.b64encode(raw).decode(),
        "WORDS": 300 if key in ("weave", "s10", "duo") else 100,
        "MASKS": "true" if key == "duo" else "false",
        "PACKED": "true" if key == "pin" else "false",
        "MARGINS": "true" if key == "c100" else "false",
        "WB": len(raw),
        "CB": len(c),
    }.items():
        js = js.replace("@" + token + "@", str(value))
    js = subprocess.run(
        [
            os.environ.get("TERSER", "terser"),
            "-c",
            "passes=3",
            "-m",
            "--format",
            "ascii_only=false",
        ],
        text=True,
        input=js,
        capture_output=True,
        check=True,
    ).stdout.strip()
    page = (HERE / "tiny.in").read_text().replace(">\n<", "><").replace("\n", "")
    page = (
        page.replace("@CB@", str(len(c)))
        .replace("@WIDTH@", str(w))
        .replace("@HEIGHT@", str(h))
        .replace("@WB@", str(len(raw)))
        .replace("@TITLE@", key.title())
        .replace("@KEY@", key)
        .replace("@CUT@", str(round(default_threshold(key) * 100)))
        .replace("@JS@", js)
    )
    if key == "c100":
        page = page.replace("</small>", "</small><div id=N></div>")
    if key == "duo":
        page = page.replace(
            "<p id=Z>",
            '<label style="display:block;width:100%"><input style="width:auto" id=M type=checkbox checked> <b id=D></b></label><p id=Z>',
        )
    size = len(page.encode())
    while True:
        data = page.replace("@SIZE@", str(size)).encode()
        if len(data) == size:
            break
        size = len(data)
    p = ROOT / "tiny" / (key + ".html")
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(data)
    print(p.name, size)


if __name__ == "__main__":
    for key in ["c100", "pin", "seed", "weave", "s10", "duo"]:
        make(key)
