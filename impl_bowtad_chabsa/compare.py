"""Paired checks and comparisons against the stored DWBoW out-of-fold predictions."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "impl_dwbow_chabsa/_data/kfold"
RUN = ROOT / "_data/kfold"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def compare():
    for f in ("folds.json", "tokenizer.model", "all/targets.npy", "all/offsets.json"):
        if (BASE/"shared"/f).read_bytes() != (RUN/"shared"/f).read_bytes():
            raise ValueError(f)
    offsets = read(RUN/"shared/all/offsets.json")
    targets = np.load(RUN/"shared/all/targets.npy")
    results = Counter()
    seen = Counter()
    nll = 0.
    eos = Counter()
    with (RUN/"generation_comparison.txt").open("w", encoding="utf-8") as out:
        for fold, split in read(RUN/"shared/folds.json").items():
            paths = (BASE/fold, RUN/fold)
            for a,b in zip(*(rows(p/"predictions.csv") for p in paths), strict=True):
                key, pos = b["document_id"], int(b["position"])
                assert key in split["test"] and pos == seen[key]
                assert all(a[k] == b[k] for k in ("document_id","position","target_id"))
                assert int(b["target_id"]) == targets[offsets[key][0]+pos]
                seen[key] += 1
                if pos >= 10:
                    results[a["target_rank"] == "1", b["target_rank"] == "1"] += 1
                    nll += float(b["loss"])
            texts = [(p/"generation.txt").read_text(encoding="utf-8").splitlines() for p in paths]
            for i, (a,b) in enumerate(zip(*(rows(p/"generation.csv") for p in paths), strict=True)):
                key = split["test"][i]
                assert a["document_id"] == b["document_id"] == key
                assert a["prompt"] == b["prompt"]
                eos["dwbow"] += int(a["eos"])
                eos["bowtad"] += int(b["eos"])
                original = texts[0][5*i+1]
                assert original == texts[1][5*i+1]
                print(f"[{fold}] {key} prompt={a['prompt']}", "原文 " + original,
                      "DWBoW " + texts[0][5*i+3], "BoWtad " + texts[1][5*i+3], "",
                      sep="\n", file=out)
    assert seen == {k:e-s for k,(s,e) in offsets.items()}
    main = read(RUN/"oof.json")["main"]
    assert results.total() == main["count"]
    assert math.isclose(nll/results.total(), main["nll"])
    assert math.isclose((results[True,True]+results[False,True])/results.total(),main["accuracy"])
    stats = dict(both=results[True,True], only_dwbow=results[True,False],
                 only_bowtad=results[False,True], neither=results[False,False], eos=eos)
    (RUN/"paired.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__ == "__main__":
    compare()
