"""Use the same NN, splits, reporting and decoding as the DWBoW benchmark."""
import argparse
from pathlib import Path
import sys

from bowtad import generator, prepare

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "impl_dwbow_chabsa"
sys.path.insert(0, str(BASE))
from benchmark import aggregate, evaluate, indices, read, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "train", "evaluate", "summary"))
    p.add_argument("--root", type=Path, default=ROOT / "_data/kfold")
    p.add_argument("--source", type=Path, default=BASE / "_data/kfold/shared")
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--gap", type=int, default=5)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--fold", type=int, choices=range(1,6))
    args = p.parse_args()
    args.data = args.root / "shared"
    args.mode = "bowtad"
    if min(args.epochs, args.batch, args.limit) < 1:
        p.error("epochs, batch, limit は正整数です")
    if args.stage == "prepare":
        prepare(args.source, args.data, args.window, args.gap)
        return
    splits = read(args.data / "folds.json")
    if args.stage == "summary":
        aggregate(args.root, splits)
        return
    offsets = read(args.data / "all/offsets.json")
    for fold, split in splits.items():
        if args.fold and fold != f"fold_{args.fold:02}":
            continue
        args.run = args.root / fold
        if args.stage == "train":
            rows = {n: indices(split[n], offsets) for n in ("train", "val")}
            train(args, fold=fold, indices=rows)
        else:
            evaluate(args.root, fold, split, args.limit, generator(args.data))
    if args.stage == "evaluate" and not args.fold:
        aggregate(args.root, splits)


if __name__ == "__main__":
    main()
