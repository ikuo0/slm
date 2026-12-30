"""Collect Gen5 training and generation metrics from completed runs."""

import csv
import json
import os
from pathlib import Path


def load(folder, stage):
    return json.loads((folder / stage / "metadata.json").read_text(encoding="utf8"))


def summarize(folder, width):
    features = load(folder, "SR1100")["stats"]
    train = load(folder, "SR2000")
    records = train["history"]
    generation = load(folder, "SR8100")["stats"]["samples"]
    if (
        features["past_feature"] != f"tfidf{width}"
        or features["dimensions"] != 24576 + width
        or len(records) != 30
        or len(generation) != 100
    ):
        raise ValueError(f"Unexpected or incomplete run: {folder}")
    row = dict(
        pattern=folder.name,
        dimensions=features["dimensions"],
        samples=features["samples"],
    )
    for epoch in (10, 20, 30):
        for key in ("accuracy", "loss"):
            row[f"{key}_{epoch}"] = records[epoch - 1][key]
    row["eos_count"] = sum(s["stop_reason"] == "eos" for s in generation)
    return row


if __name__ == "__main__":
    root = Path(
        os.environ.get(
            "GEN5_ROOT",
            Path(__file__).resolve().parents[3]
            / "_ex_data/impl_livedoor_hdc/gen5_test",
        )
    )
    rows = [summarize(root / f"G5-{w}", w) for w in (1000, 2000, 4000)]
    if len({r["samples"] for r in rows}) != 1:
        raise ValueError("Different sample counts")
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(root / "summary.csv")
