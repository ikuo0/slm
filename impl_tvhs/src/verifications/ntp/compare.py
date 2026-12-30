"""Compare aligned predictions with the same warmup and ranking rules as NTP01."""

from itertools import zip_longest
import numpy as np
from ntp import OUT, WIDTHS, tsf


def aligned(folder, keys, offsets, y):
    expected = (
        (k, i - a, int(y[i]))
        for k in keys
        for a, b in [offsets[k]]
        for i in range(a, b)
    )
    for expected_id, r in zip_longest(expected, tsf.rows(folder / "predictions.csv")):
        if r is None or expected_id != (
            r["document_id"],
            int(r["position"]),
            int(r["target_id"]),
        ):
            raise ValueError(
                f"Prediction alignment mismatch in {folder}: {expected_id}"
            )
        yield r


def aggregate(dest, splits, offsets, y):
    summaries = []

    def paired():
        for fold, split in splits.items():
            folder = dest / fold
            stats = tsf.read(folder / "metrics.json")["main"]
            summaries.append(dict(fold=fold, **stats))
            yield from aligned(folder, split["test"], offsets, y)

    stats = tsf.summarize(paired())
    oof = {r["group"]: r for r in stats if r["group"] in ("main", "all")}
    for key in ("accuracy", "top5", "top10", "nll"):
        expected = np.average(
            [s[key] for s in summaries], weights=[s["count"] for s in summaries]
        )
        np.testing.assert_allclose(oof["main"][key], expected, atol=1e-10)
    tsf.save(dest / "oof.json", oof)
    tsf.write_csv(dest / "summary.csv", summaries + [dict(fold="OOF", **oof["main"])])
    tsf.write_csv(dest / "positions.csv", stats)
    return oof["main"]


def main():
    splits, offsets, y = tsf.restore()
    results = []
    for name, folder, width in [("DWBoW32", tsf.BASE, 4096), ("NTP01", tsf.OUT, 288)]:
        if (folder / "oof.json").exists():
            for fold, split in splits.items():
                for _ in aligned(folder / fold, split["test"], offsets, y):
                    pass
            results.append(
                dict(method=name, width=width, **tsf.read(folder / "oof.json")["main"])
            )
    for method, width in WIDTHS.items():
        stats = aggregate(OUT / method, splits, offsets, y)
        results.append(dict(method=method, width=width, **stats))
    assert all(r["count"] == 196623 for r in results)
    tsf.write_csv(OUT / "comparison.csv", results)
    for row in results:
        print(
            row["method"], f"Top-1 {row['accuracy']:.3%}  PPL {row['perplexity']:.2f}"
        )
    print(
        f"TVHS02 − TVHS01: {100*(results[-1]['accuracy']-results[-2]['accuracy']):+.3f} pp"
    )


if __name__ == "__main__":
    main()
