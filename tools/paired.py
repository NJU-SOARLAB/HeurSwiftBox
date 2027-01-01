"""Regenerate a paired image bootstrap from ranked, matched VOC detections."""

from pathlib import Path
import argparse
import json
import numpy as np


def pack(pairs, path):
    from audit_voc import verify, dataset, NAMES

    images = dataset("test")
    truths = np.stack(
        [
            np.bincount(r.gt[r.gt[:, 5] == 0, 4].astype(int), minlength=len(NAMES))
            for r in images
        ]
    ).astype("<i2")
    fields = {"positives": truths}
    names = []
    for name, file in pairs:
        if not name.isidentifier() or name in names:
            raise ValueError("Use distinct identifier names for the releases")
        meta = json.loads(file.with_suffix(".json").read_text())
        assert (
            meta["split"] == "test"
            and len(images) == meta["images"]
            and meta["preset"] == "quality"
        )
        out = {}
        audit = verify(file, meta, images, out)
        assert audit["max_ap_error"] < 1e-10
        counts = out["counts_040"].sum(0)
        if "at_040" in meta or meta["threshold"] == 0.4:
            point = meta.get("at_040", meta["operating_point"])
            assert counts[3:6].sum() == sum(point["tp"]) and counts[6] == sum(
                point["fp"]
            )
        for key, data in out.items():
            fields[name + "_" + key] = data
        fields[name + "_expected"] = np.asarray(
            [meta["ranking"]["map07"], meta["ranking"]["map"]]
        )
        fields[name + "_hash"] = meta["build_hash"]
        names.append(name)
    fields["names"] = names
    np.savez_compressed(path, **fields)


def read(path):
    with np.load(path, allow_pickle=False) as fields:
        truths = fields["positives"].astype(np.int32)
        groups = {}
        for name in fields["names"].tolist():
            lengths = fields[name + "_lengths"]
            events = fields[name + "_ranks"].astype(np.int32)
            assert len(lengths) == truths.shape[1] and lengths.sum() == len(events)
            assert events.all() and np.abs(events).max() <= len(truths)
            parts = np.split(events, lengths.cumsum()[:-1])
            groups[name] = dict(
                trace=[(np.abs(a) - 1, np.flatnonzero(a > 0)) for a in parts],
                hash=str(fields[name + "_hash"]),
                expected=fields[name + "_expected"],
                counts=fields[name + "_counts_040"].astype(np.int32),
            )
    return truths, groups


def score(trace, weight, total):
    # Matching and duplicate suppression are local to a photograph. Keeping
    # a photo k times therefore repeats each ranked result exactly k times.
    # Precision increases across a run of identical TP entries, so its
    # right endpoint determines every interpolated precision in that run.
    ap = auc = 0.0
    for (ids, hits), n in zip(trace, total):
        if not n or not len(hits):
            continue
        counts = weight[ids]
        rank = np.cumsum(counts, dtype=np.int32)[hits]
        good = counts[hits]
        chosen = good > 0
        increments = good[chosen]
        tp = np.cumsum(increments, dtype=np.int32)
        prec = tp / rank[chosen]
        upper = np.maximum.accumulate(prec[::-1])[::-1]
        auc += np.dot(upper, increments) / n
        index = np.searchsorted(tp * 10, n * np.arange(11))
        ap += upper[index[index < len(upper)]].sum() / 11
    return np.array([ap, auc]) / np.count_nonzero(total)


def run(path, draws, seed):
    truths, groups = read(path)
    n = len(truths)
    rng = np.random.default_rng(seed)
    keys = (
        "map07",
        "integral_ap",
        "precision_040",
        "recall_040",
        "small_recall_040",
        "medium_recall_040",
        "large_recall_040",
    )
    values = np.empty((draws + 1, len(groups), len(keys)))
    for j in range(draws + 1):
        w = (
            np.bincount(rng.integers(n, size=n), minlength=n).astype(np.int32)
            if j
            else np.ones(n, np.int32)
        )
        total = w @ truths
        for i, obj in enumerate(groups.values()):
            values[j, i, :2] = score(obj["trace"], w, total)
            counts = w @ obj["counts"]
            tp, fp = counts[3:6].sum(), counts[6]
            values[j, i, 2:4] = tp / max(tp + fp, 1), tp / max(total.sum(), 1)
            values[j, i, 4:] = counts[3:6] / np.maximum(counts[:3], 1)
            if j == 0:
                assert counts[:3].sum() == total.sum()
                np.testing.assert_allclose(
                    values[j, i, :2], obj["expected"], atol=1e-10, rtol=0
                )

    def summary(a):
        bounds = np.quantile(a[1:], [0.025, 0.975], axis=0)
        return {
            k: dict(
                estimate=float(a[0, j]),
                p025=float(bounds[0, j]),
                p975=float(bounds[1, j]),
            )
            for j, k in enumerate(keys)
        }

    names = list(groups)
    result = dict(
        images=n,
        draws=draws,
        seed=seed,
        unit="fraction",
        size_groups="sqrt(box area) / longer image side: small < 0.12, medium [0.12, 0.32), large >= 0.32. Suffix 040 means a fixed score threshold of 0.40.",
        method="Paired percentile bootstrap. Resample full images with replacement, use identical multiplicities for all releases and preserve stable tie order. Fixed trained models. No retraining, labeling or domain-shift uncertainty.",
        releases={},
        difference={},
    )
    for i, key in enumerate(names):
        result["releases"][key] = dict(
            model_then_wasm_sha256=groups[key]["hash"], **summary(values[:, i])
        )
        if i + 1 < len(names):
            result["difference"][names[-1] + "_minus_" + key] = summary(
                values[:, -1] - values[:, i]
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports/web/paired.npz",
    )
    p.add_argument(
        "--build",
        nargs="+",
        metavar="NAME=PREDICTIONS.npz",
        help="Rebuild the compact rank archive using VOC annotations and eval_wasm outputs",
    )
    p.add_argument("--save", type=Path)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20270101)
    args = p.parse_args()
    if args.draws < 1:
        p.error("At least one resample is required")
    if args.build:
        pack(
            [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.build],
            args.archive,
        )
    results = json.dumps(run(args.archive, args.draws, args.seed), indent=2) + "\n"
    if args.save:
        args.save.write_text(results)
    else:
        print(results, end="")
