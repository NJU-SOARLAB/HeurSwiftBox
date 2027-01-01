"""Regenerate a paired image bootstrap from ranked, matched VOC detections."""

from pathlib import Path
import argparse
import json
import numpy as np


def pack(pairs, path, base=None, cut=40):
    from audit_voc import verify, dataset, NAMES

    images = dataset("test")
    truths = np.stack(
        [
            np.bincount(r.gt[r.gt[:, 5] == 0, 4].astype(int), minlength=len(NAMES))
            for r in images
        ]
    ).astype("<i2")
    fields = {"positives": truths, "cut": cut}
    names = []
    if base is not None:
        with np.load(base, allow_pickle=False) as prior:
            if int(prior.get("cut", 40)) != cut:
                raise ValueError(
                    "Cannot combine archives with different score thresholds"
                )
            if not np.array_equal(prior["positives"], truths):
                raise ValueError("VOC image order or ground truth changed")
            names = prior["names"].tolist()
            fields.update({k: prior[k] for k in prior.files if k != "names"})
    for name, file in pairs:
        if not name.isidentifier() or name in names:
            raise ValueError("Use distinct identifier names for the releases")
        meta = json.loads(file.with_suffix(".json").read_text())
        assert (
            meta["split"] == "test"
            and len(images) == meta["images"]
            and meta["preset"] in ("quality", "fixed")
        )
        out = {}
        audit = verify(file, meta, images, out, cut)
        assert audit["max_ap_error"] < 1e-10
        counts = out[f"counts_{cut:03d}"].sum(0)
        if f"at_{cut:03d}" in meta or meta["threshold"] == cut / 100:
            point = meta.get(f"at_{cut:03d}", meta["operating_point"])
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
        cut = int(fields.get("cut", 40))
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
                counts=fields[f"{name}_counts_{cut:03d}"].astype(np.int32),
            )
    return truths, groups, cut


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


def run(path, draws, seed, all_pairs=False):
    truths, groups, cut = read(path)
    n = len(truths)
    rng = np.random.default_rng(seed)
    keys = (
        "map07",
        "integral_ap",
        f"precision_{cut:03d}",
        f"recall_{cut:03d}",
        f"small_recall_{cut:03d}",
        f"medium_recall_{cut:03d}",
        f"large_recall_{cut:03d}",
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
        size_groups=f"sqrt(box area) / longer image side: small < 0.12, medium [0.12, 0.32), large >= 0.32. Suffix {cut:03d} means a fixed score threshold of {cut / 100:.2f}.",
        method="Paired percentile bootstrap. Resample full images with replacement, use identical multiplicities for all releases and preserve stable tie order. Fixed trained models. No retraining, labeling or domain-shift uncertainty.",
        releases={},
        difference={},
    )
    for i, key in enumerate(names):
        result["releases"][key] = dict(
            model_then_wasm_sha256=groups[key]["hash"], **summary(values[:, i])
        )
        if i == len(names) - 1:
            continue
        start = i + 1 if all_pairs else len(names) - 1
        for j in range(start, len(names)):
            result["difference"][names[j] + "_minus_" + key] = summary(
                values[:, j] - values[:, i]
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
    p.add_argument(
        "--base", type=Path, help="Extend the rank archive of a previous release"
    )
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument(
        "--all-pairs",
        action="store_true",
        help="Compare every pair in the same bootstrap draws",
    )
    p.add_argument(
        "--cut", type=int, default=40, help="Common threshold in percent when building"
    )
    p.add_argument("--seed", type=int, default=20270101)
    args = p.parse_args()
    if args.draws < 1:
        p.error("At least one resample is required")
    if not 0 <= args.cut <= 100 or (args.cut != 40 and not args.build):
        p.error(
            "Use --cut 0..100 with --build. Existing archives store their own thresholds."
        )
    if args.base and not args.build:
        p.error("--base requires --build")
    if args.build:
        pack(
            [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.build],
            args.archive,
            args.base,
            args.cut,
        )
    results = (
        json.dumps(run(args.archive, args.draws, args.seed, args.all_pairs), indent=2)
        + "\n"
    )
    if args.save:
        args.save.write_text(results)
    else:
        print(results, end="")
