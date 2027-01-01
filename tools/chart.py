"""Generate the offline size and accuracy explorer from the release reports."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(key):
    return json.loads((REPORTS / key).read_text())


def rows():
    sizes = load("sizes.json")["detectors"]
    tiny = load("mini/eval.json")["models"]
    result = []
    for key, size in sizes.items():
        if size["classes"] != 20:
            continue
        score = tiny[key] if key in tiny else load(f"voc/{key}-quality.json")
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
    values = [rows(), history(), recall()]
    result = doc.replace(
        "__METRICS__", json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    )
    result = result.replace("__COUNT__", str(len(values[0])))
    (REPORTS / "tradeoff.html").write_text(result, encoding="utf-8")
