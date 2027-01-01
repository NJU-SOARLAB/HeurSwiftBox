"""Build a standalone, offline-readable comparison page. Uses only frozen reports."""

import argparse
import base64
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import json
import runpy
import shutil
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
REPORTS = ROOT / "reports/benchmarks"
FILES = ("summary.csv", "classes.csv", "results.json")
PACK = "HeurSwiftBox-Benchmarks"
MEASURES = (
    "p50",
    "p95",
    "mean",
    "fps",
    "init_ms",
    "peak_rss",
    "peak_increase",
    "mask_frames",
    "linear_bytes",
)
CLASSES = (
    "AP50",
    "AP",
    "AP75",
    "APs",
    "APm",
    "APl",
    "AR1",
    "AR10",
    "AR100",
    "ARs",
    "ARm",
    "ARl",
    "integral50",
    "integral75",
    "mIoU",
    "dice",
    "fgIoU",
    "pxPrecision",
    "pxRecall",
    "IoU50",
    "IoU75",
    "coverage",
    "species",
)
SCALE = 10**10  # same precision as publish_results.rounded


def pack(row, names):
    """Lossless unsigned varints for the per-label table and count curves.

    Store only the metrics defined for this protocol. Reserve zero for a
    missing value so a measured zero is distinguishable from an absent class.
    """
    stream = bytearray()

    def put(n):
        assert isinstance(n, int) and 0 <= n < 2**53
        while n > 127:
            stream.append(128 | (n & 127))
            n >>= 7
        stream.append(n)

    metrics = row["metrics"]
    assert set(metrics).issubset(CLASSES)
    for c in row["by_class"]:
        assert c["metrics"].keys() == metrics.keys()
        put(names.index(c["label"]))
        put(c["gt"])
        for k in metrics:
            score = c["metrics"][k]
            if score is None:
                put(0)
            else:
                n = round(score * SCALE)
                assert n / SCALE == score
                put(1 + n)
    for sequence in row.get("curve", ()):
        assert len(sequence) == 101
        put(sequence[0])
        for a, b in zip(sequence, sequence[1:]):
            put(a - b)
    if "curve" in row:
        for c in row["by_class"]:
            put(c["tp"])
            put(c["fp"])
    return base64.b64encode(stream).decode("ascii")


def compact(data):
    # Keep raw JSON and CSV available as downloads. Inline only the columns
    # used by the interface so it can also open under file:// without fetch.
    names = list(data["zh"])
    timing = data["timing"]
    chrome = timing["browser"]
    info = dict(
        browser=next((c["browser"] for c in chrome.values()), None),
        ort=timing["ort_web"],
    )
    stats = {}
    for engine in ("cpu", "browser"):
        stats[engine] = {}
        for model, record in timing[engine].items():
            stats[engine][model] = {
                task: {k: values[k] for k in MEASURES if k in values}
                for task, values in record.items()
                if task in ("box", "mask")
            }
    counts = data.get("audit")
    payload = dict(
        zh=data["zh"],
        env=data["environment"],
        meta=info,
        models=data["models"],
        rows=[],
        splits=data["splits"],
        sources=data["sources"],
        metrics=list(CLASSES),
        scale=SCALE,
        prompt=data["prompt"],
        bootstrap=data.get("bootstrap"),
        timing=stats,
        draft=bool(data.get("partial")),
        audit={k: counts[k] for k in ("entries", "distinct", "pairs", "splits")}
        if counts
        else None,
    )
    for r in data["rows"]:
        copy = {
            k: v
            for k, v in r.items()
            if k not in ("by_class", "program", "at25", "curve")
        }
        copy["series"] = pack(r, names)
        payload["rows"].append(copy)
    return payload


def archive(files):
    """One self-contained page, the data behind it and checksums. No input photos."""
    assert set(files) == {*FILES, "index.html"}
    checks = "".join(
        sha256(data).hexdigest() + "  " + key + "\n"
        for key, data in sorted(files.items())
    )
    stream = BytesIO()
    with ZipFile(stream, "w") as zipfile:
        for name, data in sorted({**files, "SHA256SUMS": checks.encode()}.items()):
            info = ZipInfo(PACK + "/" + name, date_time=(2027, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            zipfile.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def fallback(report):
    """Two readable comparisons for offline readers without JavaScript."""
    rows = {
        (x["task"], x["split"], x["model"]): x
        for x in report["rows"]
        if x["view"] == "common"
    }
    parts = [
        '<article class="paper static-data">',
        "<p>共同类别实测，只比较同一行。启用 JavaScript 可选其他模型并查看逐类表现。</p>",
        "<p>Shared labels. Compare scores within each row. Enable JavaScript for other models and class details.</p>",
    ]
    for task, a, b, title in (
        ("box", "max", "fast4", "目标检测 · Detection"),
        ("mask", "duo", "v5w", "自动分割 · Segmentation"),
    ):

        def name(key):
            item = report["models"][key]
            size = item["box" if task == "box" else "mask_cost"]["bytes"]
            return f"{escape(item['name'])} · {size:,} B"

        parts.extend(
            [
                f"<h2>{title}</h2><p>A · {name(a)}<br>B · {name(b)}</p>",
                "<table><thead><tr><th>数据集 · Dataset</th><th>A</th><th>B</th></tr></thead><tbody>",
            ]
        )
        for split, label in report["dataset_names"].items():
            if not all((task, split, model) in rows for model in (a, b)):
                continue
            x, y = (rows[task, split, k] for k in (a, b))
            metric = "mIoU" if "mIoU" in x["metrics"] else "AP50"
            description = f"{x['photos']:,} · {metric} · {x['protocol']}"
            parts.append(
                f"<tr><td>{escape(label)}<small>{description}</small></td><td>{x['metrics'][metric]:.2%}</td><td>{y['metrics'][metric]:.2%}</td></tr>"
            )
        parts.append("</tbody></table>")
    parts.extend(
        [
            "<p>HeurSwiftBox 计入 Wasm 和参数。神经网络文件只含图与权重。W4 是本地量化版本。</p>",
            "<p>Wasm plus parameters versus neural graphs and weights. W4 models are local conversions.</p>",
            '<div><a href="./summary.csv">CSV ↓</a> · <a href="./classes.csv">逐类 · Classes ↓</a> · <a href="./results.json">JSON ↓</a></div>',
            "</article>",
        ]
    )
    return "".join(parts)


def build(root=REPORTS, site=None, *, draft=False):
    raw = json.loads((root / "results.json").read_bytes())
    if raw["partial"] and not draft:
        raise ValueError("A draft cannot be published")
    data = json.dumps(
        compact(raw), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    css = (WEB / "results.css").read_text() + "\n" + (WEB / "pareto.css").read_text()
    js = "\n".join((WEB / f).read_text() for f in ("datasets.js", "pareto.js", "results.js"))
    js += "\n" + runpy.run_path(str(WEB / "source_view.py"))["build"](raw["models"])
    template = (WEB / "results.html").read_text()
    assert "</script" not in js.lower() and "</style" not in css.lower()
    html = (
        template.replace("__STYLE__", css)
        .replace("__FALLBACK__", fallback(raw))
        .replace("__PROGRAM__", js)
        .replace("__DATA__", data)
    )
    page = root / "index.html"
    page.write_text(html)
    print(page, len(html.encode()), "bytes")
    if site:
        dest = site / "benchmarks"
        dest.mkdir(exist_ok=True, parents=True)
        for filename in (*FILES, "index.html"):
            shutil.copyfile(root / filename, dest / filename)
        (dest / (PACK + ".zip")).write_bytes(
            archive({f: (root / f).read_bytes() for f in (*FILES, "index.html")})
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft", type=Path, help="preview a local, incomplete sample")
    p.add_argument("--site", type=Path)
    opts = p.parse_args()
    if opts.draft and opts.site:
        raise ValueError("Draft is local only")
    build(opts.draft or REPORTS, opts.site, draft=bool(opts.draft))
