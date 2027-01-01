"""Generate the offline size and accuracy explorer from the release reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(key):
    return json.loads((REPORTS / key).read_text())


def rows():
    all_sizes = load("sizes.json")
    sizes = all_sizes["detectors"]
    tiny = load("mini/eval.json")["models"]
    result = []
    for key, size in sizes.items():
        if size["classes"] != 20:
            continue
        score = tiny[key] if key in tiny else load(f"voc/{key}-quality.json")
        if key == "duo":
            size = all_sizes["segmentation"]["duomask"]
        assert score["images"] == 4952
        point = score.get("web_point", score["operating_point"])
        row = dict(
            name={"swiftbox": "标准版", "c320": "C 568"}.get(key, key.title()),
            key=key,
            c=size["source_with_parameters"],
            w=size["wasm_with_parameters"],
            data=size["external_parameter_bytes"],
            machine=size.get("x86_64_text_with_parameters"),
            ap=100 * score["ranking"]["map07"],
            p=100 * point["precision"],
            r=100 * point["recall"],
            cut=score.get("web_threshold", score.get("threshold", 0.28)),
            compact=key in tiny,
        )
        if key == "c100":
            row["shuffled"] = (
                100 * load("mini/c100-shuffle.json")["map07"]["shuffled_mean"]
            )
        result.append(row)
    return sorted(result, key=lambda f: f["c"])


def history():
    result = []
    compare = load("web/paired.json")
    for item in load("web/history.json"):
        name = item["release"]
        assert (
            item["model_then_wasm_sha256"]
            == compare["releases"][name]["model_then_wasm_sha256"]
        )
        result.append(
            dict(
                key=name,
                name=name.upper(),
                c=item["source_with_parameters"],
                w=item["wasm_with_parameters"],
                data=item["parameter_bytes"],
                ap=100 * item["map07"],
                p=100 * item["at_040"]["precision"],
                r=100 * item["at_040"]["recall"],
                cut=0.4,
                views=item["views"],
            )
        )
    return result


def compact_series(detectors):
    """All points use the same .28 cutoff, independently of the UI defaults."""
    stats = load("mini/paired.json")
    v11 = load("mini/history.json")["v11"]["s10"]
    by_name = {d["key"]: d for d in detectors}
    by_name["v11"] = dict(c=v11["size_c"], w=v11["size_wasm"])
    rows = []
    for key, name in (
        ("weave", "Weave"),
        ("duo", "Duo"),
        ("v11", "S10 v11"),
        ("s10", "S10 v12"),
    ):
        item = by_name[key]
        report = stats["releases"][key]
        gap = stats["difference"].get("s10_minus_" + key)
        rows.append(
            dict(
                key=key,
                name=name,
                c=item["c"],
                w=item["w"],
                ap=100 * report["map07"]["estimate"],
                p=100 * report["precision_028"]["estimate"],
                r=100 * report["recall_028"]["estimate"],
                cut=0.28,
                compact=True,
                gap=gap["map07"]
                if gap
                else stats["difference"]["s10_minus_v11"]["map07"],
            )
        )
    return rows


def masks(detectors):
    kernel = load("sizes.json")["segmentation"]["swiftmask"]
    by_name = {d["key"]: d for d in detectors}
    rows = []
    for key, label in (
        ("weave", "Weave"),
        ("duo", "Duo"),
        ("s10", "S10"),
        ("swiftbox", "Max"),
    ):
        tag = "auto" if key == "swiftbox" else key
        v = load(f"masks/voc07-test-{tag}.json")
        c = load(f"masks/coco-val-{tag}.json")
        item = by_name[key]
        rows.append(
            dict(
                key=key,
                name=label,
                c=item["c"] + (0 if key == "duo" else kernel["source_with_parameters"]),
                w=item["w"] + (0 if key == "duo" else kernel["wasm_with_parameters"]),
                ap=100 * v["mask"]["map07"],
                filled=100 * v["filled_box"]["map07"],
                coco=100 * c["mask"]["metrics"]["AP50"],
            )
        )
    return rows


def recall():
    comparison = load("web/paired.json")
    releases = comparison["releases"]
    prev, current = list(releases)[-2:]
    delta = comparison["difference"][current + "_minus_" + prev]
    audit = load("web/audit-quality.json")
    groups = audit["by_size"]
    result = []
    for title, prefix, n in [
        ("小目标", "small_", groups["below_0.12"]["n"]),
        ("中目标", "medium_", groups["0.12_to_0.32"]["n"]),
        ("大目标", "large_", groups["0.32_and_above"]["n"]),
        ("全部", "", audit["non_difficult"]),
    ]:
        k = prefix + "recall_040"
        result.append(
            dict(
                key=k,
                name=title,
                n=n,
                before=100 * releases[prev][k]["estimate"],
                after=100 * releases[current][k]["estimate"],
                delta=100 * delta[k]["estimate"],
                low=100 * delta[k]["p025"],
                high=100 * delta[k]["p975"],
            )
        )
    return result


if __name__ == "__main__":
    doc = (ROOT / "tools/chart.in").read_text()
    detectors = rows()
    values = [
        detectors,
        history(),
        recall(),
        compact_series(detectors),
        masks(detectors),
    ]
    result = doc.replace(
        "__METRICS__", json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    )
    result = result.replace("__COUNT__", str(len(values[0])))
    (REPORTS / "tradeoff.html").write_text(result, encoding="utf-8")
