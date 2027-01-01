"""Build offline, single-program and full release archives from a checked Git commit."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))
from bundle import core_archive
from benchmarks import FILES as REPORT_FILES, archive as comparison_archive


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def checksums(files):
    return "".join(
        f"{sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files)
    ).encode()


def zip_bytes(folder, files, executable, stamp):
    items = dict(files, SHA256SUMS=checksums(files))
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(items.items()):
            f = ZipInfo(folder + "/" + name, stamp)
            f.create_system = 3
            mode = 0o755 if name in executable else 0o644
            f.external_attr = (stat.S_IFREG | mode) << 16
            z.writestr(f, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(buf) as z:
        for name, data in items.items():
            if z.read(folder + "/" + name) != data:
                raise ValueError("archive differs for " + name)
    return buf.getvalue()


def compact(files, name, sha):
    duo = name == "Duo"
    key = name.lower()
    base = "mask/release/duomask" if duo else "mini/release/s10"
    paths = [f"{base}{suffix}" for suffix in (".c", ".wasm", "-scalar.wasm")]
    paths.extend([f"tiny/{key}.html", "mini/s10/s10.h", "mask/swiftmask.h"])
    if not duo:
        paths.extend(["mask/release/swiftmask.c", "mask/release/swiftmask.wasm"])
    items = {Path(p).name: files[p] for p in paths}
    if duo:
        items["example.c"] = (
            files["examples/duo.c"]
            .replace(b"../mini/s10/", b"")
            .replace(b"../mask/", b"")
            .replace(b"examples/duo.c", b"example.c")
            .replace(b"mask/release/duomask.c", b"duomask.c")
        )
    guide = f"https://github.com/NJU-SOARLAB/HeurSwiftBox/tree/{sha}"
    url = f"https://www.soar-lab.org/swiftbox/?model={key}&task=segment"
    threshold = json.loads(files["reports/mini/eval.json"])["models"][key][
        "web_threshold"
    ]
    sources = "duomask.c" if duo else "s10.c swiftmask.c"
    zh = (
        "Duo 的一个文件里同时有检测和分割函数。"
        if duo
        else "S10 网页只做检测。独立分割函数在 swiftmask.c 中。"
    )
    en = (
        "Duo contains both entry points. Compile example.c with duomask.c for raw RGBA input."
        if duo
        else "The S10 camera runs detection. Use swiftmask.c for optional segmentation."
    )
    items["README.md"] = f"""# HeurSwiftBox · {name}

[手机试用 / Live demo]({url}) · [Detection guide]({guide}/mini/s10) · [Mask guide]({guide}/mask) · [Evaluation]({guide}/docs/report.md)

直接打开 {key}.html 即可离线选照片。浏览器限制相机权限时，请用上面的 HTTPS 链接。图片保留在本机。{zh}

检测函数 d 接收 512×384 RGBA 和独立的 4 MiB 工作区。输出 60 行，每行 5 个浮点数，分别是左、上、右、下和排序分数。行号从零开始，对 20 取余就是 VOC 类别号。默认显示阈值为 {threshold:.2f}。分割函数 m 逐个处理矩形框，输出框内二值掩码。调用方负责提供合法的坐标和缓冲区，详见两个头文件。

Open {key}.html for offline photos. Use the HTTPS link for the full editor and camera. {en}

The C and Wasm versions each include all parameters. Pick one Wasm build for your browser. The scalar version works without SIMD. Call d with 512×384 packed RGBA, 60 rows of five floats and a 4 MiB workspace. Each row gives left, top, right, bottom and a score. Use row index modulo 20 for the VOC class. The default display cutoff is {threshold:.2f}. Call m on one in-bounds integer crop at a time. Both C APIs require valid caller-owned buffers as described in the headers.

```sh
cc -std=c11 -O3 -ffp-contract=off -fno-math-errno -fPIC -shared {sources} -lm -o libheur.so
sha256sum --quiet -c SHA256SUMS
```
""".encode()
    return items


def native_files(files):
    targets = [
        "libswiftbox.so",
        "libswiftbox80.so",
        "libswiftbox_s.a",
        "libswiftbox80_s.a",
        "libswiftmask.so",
        "swiftbox",
        "swiftbox-80",
        "swiftbox-mini",
        "swiftbox-nano",
    ]
    mini = [
        Path(p).stem
        for p in files
        if p.startswith("mini/release/") and p.endswith(".c")
    ]
    targets.extend(
        f"mini/{name}.so" for name in mini + ["duomask", "pin-x64", "seed-x64"]
    )
    for entry in targets:
        yield "build/" + entry


def build(out, native):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("choose a new or empty output directory")
    git("diff", "--quiet", "HEAD", "--")
    sha = git("rev-parse", "HEAD").decode().strip()
    stamp = time.gmtime(int(git("log", "-1", "--format=%ct", sha)))[:6]
    subprocess.run(
        [sys.executable, "tests/release.py", *([] if native else ["--portable"])],
        cwd=ROOT,
        check=True,
    )
    files = {}
    executable = set()
    # Read tracked files from Git. Dataset caches and local settings stay out.
    with tarfile.open(fileobj=BytesIO(git("archive", "--format=tar", sha))) as source:
        for item in source:
            if item.isfile():
                files[item.name] = source.extractfile(item).read()
                if item.mode & 0o111:
                    executable.add(item.name)
    if native:
        for name in list(native_files(files)):
            files[name] = (ROOT / name).read_bytes()
            executable.add(name)
    assets = {
        "SwiftBox.zip": zip_bytes("SwiftBox", files, executable, stamp),
        "SwiftBox.html": files["SwiftBox.html"],
        "SwiftBox-Core.zip": core_archive(),
        "HeurSwiftBox-Benchmarks.zip": comparison_archive(
            {
                name: files["reports/benchmarks/" + name]
                for name in (*REPORT_FILES, "index.html")
            }
        ),
    }
    meta = json.loads(files["reports/deployment.json"])["assets"]
    if (
        sha256(assets["SwiftBox-Core.zip"]).hexdigest()
        != meta["SwiftBox-Core.zip"]["sha256"]
    ):
        raise ValueError("standalone C++ archive differs from the site")
    for name in ("Duo", "S10"):
        full = "HeurSwiftBox-" + name
        items = compact(files, name, sha)
        assets[full + ".zip"] = zip_bytes(full, items, set(), stamp)
        for filename, data in items.items():
            if filename.endswith((".html", ".wasm", ".c")) and filename != "example.c":
                assets[filename] = data
    assets["SHA256SUMS"] = checksums(assets)
    out.mkdir(exist_ok=True, parents=True)
    for name, data in sorted(assets.items()):
        (out / name).write_bytes(data)
        print(name, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--native",
        action="store_true",
        help="Include prebuilt Linux x86-64 libraries and programs",
    )
    config = parser.parse_args()
    build(config.out, config.native)
