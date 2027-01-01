"""Produce the portable page. No network imports or external media."""

from pathlib import Path
import subprocess, os, base64

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def make(key):
    raw = (ROOT / "mini/release" / f"{key}.wasm").read_bytes()
    c = (ROOT / "mini/release" / f"{key}.c").read_bytes()
    w, h = (512, 512) if key == "pin" else (512 if key == "c100" else 576, 320)
    if key == "s10":
        w, h = 512, 384
    size = 4 * w * h
    work = 4194304 if key == "s10" else 0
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
        "WORDS": 300 if key in ("weave", "s10") else 100,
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
        .replace(
            "@CUT@", "90" if key == "c100" else "60" if key in ("seed", "pin") else "28"
        )
        .replace("@JS@", js)
    )
    if key == "c100":
        page = page.replace("</small>", "</small><div id=N></div>")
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
    for key in ["c100", "pin", "seed", "weave", "s10"]:
        make(key)
