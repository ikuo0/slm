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


def compare(run=RUN, base=BASE, output=None):
    output = output or run
    output.mkdir(parents=True, exist_ok=True)
    for f in ("folds.json", "tokenizer.model", "all/targets.npy", "all/offsets.json"):
        if (base/"shared"/f).read_bytes() != (run/"shared"/f).read_bytes():
            raise ValueError(f)
    labels = ("DWBoW", "DWBoW+TOS")
    keys = ("dwbow", "dwbowtos")
    columns = ("dwbow", "tos")
    base_tos = read(base/"shared/metadata.json").get("tos")
    if base_tos:
        pads = [m.get("padding", 0) for m in (base_tos, read(run/"shared/metadata.json")["tos"])]
        labels = tuple(f"TOS (padding={v:g})" for v in pads)
        if pads[0] == pads[1]:
            widths = [read(p/"fold_01/config.json").get("hidden", 256) for p in (base, run)]
            labels = tuple(f"TOS (hidden={w}×2)" for w in widths)
        keys = columns = ("base", "run")
    offsets = read(run/"shared/all/offsets.json")
    targets = np.load(run/"shared/all/targets.npy")
    results = Counter()
    position = {}
    per_doc = {}
    seen = Counter()
    nll = 0.
    eos = Counter()
    with (output/"generation_comparison.txt").open("w", encoding="utf-8") as out:
        for fold, split in read(run/"shared/folds.json").items():
            paths = (base/fold, run/fold)
            for a,b in zip(*(rows(p/"predictions.csv") for p in paths), strict=True):
                key, pos = b["document_id"], int(b["position"])
                assert key in split["test"] and pos == seen[key]
                assert all(a[k] == b[k] for k in ("document_id","position","target_id"))
                assert int(b["target_id"]) == targets[offsets[key][0]+pos]
                seen[key] += 1
                if pos >= 10:
                    results[a["target_rank"] == "1", b["target_rank"] == "1"] += 1
                    nll += float(b["loss"])
                    start = min(1024, 1 << (pos.bit_length()-1)) if pos >= 16 else 10
                    for groups, label in ((position, start), (per_doc, key)):
                        total = groups.setdefault(label, np.zeros(5))
                        total += [1, a["target_rank"] == "1", b["target_rank"] == "1",
                                  float(a["loss"]), float(b["loss"])]
            texts = [(p/"generation.txt").read_text(encoding="utf-8").splitlines() for p in paths]
            for i, (a,b) in enumerate(zip(*(rows(p/"generation.csv") for p in paths), strict=True)):
                key = split["test"][i]
                assert a["document_id"] == b["document_id"] == key
                assert a["prompt"] == b["prompt"]
                eos[keys[0]] += int(a["eos"])
                eos[keys[1]] += int(b["eos"])
                original = texts[0][5*i+1]
                assert original == texts[1][5*i+1]
                print(f"[{fold}] {key} prompt={a['prompt']}", "原文 " + original,
                      labels[0] + " " + texts[0][5*i+3], labels[1] + " " + texts[1][5*i+3], "",
                      sep="\n", file=out)
    assert seen == {k:e-s for k,(s,e) in offsets.items()}
    main = read(run/"oof.json")["main"]
    assert results.total() == main["count"]
    assert math.isclose(nll/results.total(), main["nll"])
    assert math.isclose((results[True,True]+results[False,True])/results.total(),main["accuracy"])
    stats = dict(both=results[True,True], only_dwbow=results[True,False],
                 only_dwbowtos=results[False,True], neither=results[False,False], eos=eos)
    if base_tos:
        stats.update(base=labels[0], run=labels[1], only_base=stats.pop("only_dwbow"),
                     only_run=stats.pop("only_dwbowtos"))
    (output/"paired.json").write_text(json.dumps(stats,indent=2))
    for name, groups in (("position", position), ("document", per_doc)):
        with (output/f"{name}_comparison.csv").open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow([name, "n", f"{columns[0]}_acc", f"{columns[1]}_acc", "delta_pp",
                        f"{columns[0]}_nll", f"{columns[1]}_nll"])
            for label, (n, a, b, x, y) in sorted(groups.items()):
                w.writerow([label, int(n), a/n, b/n, 100*(b-a)/n, x/n, y/n])
    print(stats)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.base, args.output)
