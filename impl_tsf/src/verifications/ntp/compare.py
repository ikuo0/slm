"""Verify one-to-one coverage and compare NTP01 with recent32 only."""

from collections import Counter
import numpy as np
from ntp import BASE, OUT, BOS, FUTURE, indices, read, save, rows, summarize, write_csv


def calculate(path, fold):
    return list(rows(path / fold / "predictions.csv"))


def compare():
    splits = read(OUT / "folds.json")
    offsets = read(OUT / "offsets.json")
    y = np.load(OUT / "targets.npy")
    counts = Counter()
    summaries = []
    documents = []

    def paired():
        for fold, split in splits.items():
            train = indices(split["train"], offsets)
            held_out = indices(split["val"] + split["test"], offsets)
            assert not np.intersect1d(train, held_out).size
            freq = np.bincount(y[train], minlength=FUTURE + 1)
            freq[BOS] = len(split["train"])
            table = np.load(OUT / fold / "tbe.npy")
            np.testing.assert_allclose(
                np.linalg.norm(table, axis=1) ** 3,
                (freq + 1) / (freq.max() + 1),
                atol=1e-12,
            )
            base = calculate(BASE, fold)
            new = calculate(OUT, fold)
            assert (
                len(new)
                == len(base)
                == sum(offsets[k][1] - offsets[k][0] for k in split["test"])
            )
            per_doc = {key: Counter() for key in split["test"]}
            for a, b in zip(base, new, strict=True):
                key = b["document_id"]
                pos = int(b["position"])
                assert all(
                    a[field] == b[field]
                    for field in ("document_id", "position", "target_id")
                )
                assert pos == per_doc[key]["positions"]
                per_doc[key]["positions"] += 1
                assert y[offsets[key][0] + pos] == int(b["target_id"])
                for r in (a, b):
                    assert (r["target_id"] == r["predicted_id"]) == (
                        int(r["target_rank"]) == 1
                    )
                if pos >= 10:
                    label = (
                        ("both" if a["target_rank"] == "1" else "ntp")
                        if b["target_rank"] == "1"
                        else ("dwbow" if a["target_rank"] == "1" else "neither")
                    )
                    per_doc[key][label] += 1
                    counts[label] += 1
                yield b
            for key, c in per_doc.items():
                assert c["positions"] == offsets[key][1] - offsets[key][0]
                documents.append(
                    dict(
                        fold=fold,
                        document_id=key,
                        n=c["positions"] - 10,
                        **{
                            label: c[label]
                            for label in ("both", "dwbow", "ntp", "neither")
                        }
                    )
                )
            summaries.append(
                dict(fold=fold, **read(OUT / fold / "metrics.json")["main"])
            )

    stats = summarize(paired())
    summary = {r["group"]: r for r in stats if r["group"] in ("main", "all")}
    assert len(documents) == 230 and len({r["document_id"] for r in documents}) == 230
    assert summary["main"]["count"] == sum(counts.values()) == 196623
    assert summary["all"]["count"] == len(y) == 198923
    baseline = read(BASE / "oof.json")["main"]
    assert np.isclose(baseline["accuracy"], (counts["both"] + counts["dwbow"]) / 196623)
    assert np.isclose(
        summary["main"]["accuracy"], (counts["both"] + counts["ntp"]) / 196623
    )
    save(OUT / "oof.json", summary)
    write_csv(OUT / "summary.csv", summaries + [dict(fold="OOF", **summary["main"])])
    write_csv(OUT / "documents.csv", documents)
    write_csv(OUT / "positions.csv", stats)
    write_csv(
        OUT / "comparison.csv",
        [
            dict(
                metric=k, dwbow=v, ntp=summary["main"][k], delta=summary["main"][k] - v
            )
            for k, v in baseline.items()
            if k not in ("count", "group", "start")
        ],
    )
    print(summary, counts)
    print(Counter(np.sign(d["ntp"] - d["dwbow"]) for d in documents))


if __name__ == "__main__":
    compare()
