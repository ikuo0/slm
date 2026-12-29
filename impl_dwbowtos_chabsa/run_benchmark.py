"""Use the same NN, splits, reporting and decoding as the DWBoW benchmark."""
import argparse
from pathlib import Path
import sys

from tos import LEVELS, WINDOW, generator, prepare

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "impl_dwbow_chabsa"
sys.path.insert(0, str(BASE))
from benchmark import aggregate, evaluate, indices, read, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "train", "evaluate", "summary"))
    p.add_argument("--root", type=Path, default=ROOT / "_data/kfold")
    p.add_argument("--source", type=Path, default=BASE / "_data/kfold/shared")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--hidden", type=int, help="train: units in each of the two hidden layers")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--limit", type=int, default=1024)
    p.add_argument("--fold", type=int, choices=range(1,6))
    p.add_argument("--recent-only", action="store_true", help="prepare: omit history.npy")
    p.add_argument("--tos-scale", type=float, help="prepare: scale all TOS levels")
    p.add_argument("--tos-window", type=int, choices=LEVELS)
    p.add_argument("--tos-padding", type=float, help="prepare: normalized padding before pooling and scaling")
    args = p.parse_args()
    if args.hidden is not None and (args.stage != "train" or args.hidden < 1):
        p.error("--hidden は train で正整数を指定してください")
    if args.stage != "prepare" and (args.tos_padding is not None or args.tos_window or args.recent_only or args.tos_scale is not None):
        p.error("特徴量設定は prepare で指定してください")
    args.data = args.root / "shared"
    args.mode = "dwbowtos"
    if min(args.epochs, args.batch, args.limit) < 1:
        p.error("epochs, batch, limit は正整数です")
    if args.stage == "prepare":
        prepare(args.source, args.data, recent_only=args.recent_only, window=args.tos_window or WINDOW,
                padding=args.tos_padding or 0.0,
                scale=1.0 if args.tos_scale is None else args.tos_scale)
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
            train(args, fold=fold, indices=rows, hidden=args.hidden or 256)
        else:
            evaluate(args.root, fold, split, args.limit, generator(args.data))
    if args.stage == "evaluate" and not args.fold:
        aggregate(args.root, splits)


if __name__ == "__main__":
    main()
