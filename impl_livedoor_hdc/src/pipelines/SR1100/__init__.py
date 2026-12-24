"""学習用の特徴量と正解ラベルを作成する。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from libs import features


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    return {
        "stats": features.run(
            paths["tokens"],
            paths["x"],
            paths["y"],
            paths["basis"],
            threads=args.threads,
            weight=args.weight,
            seed=args.seed,
            hdc_dim=args.hdc_dim,
            hdc_context_length=args.hdc_context_length,
        )
    }
