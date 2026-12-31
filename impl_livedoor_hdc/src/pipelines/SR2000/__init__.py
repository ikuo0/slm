"""モデルの学習と次トークン推定。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from libs import model


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    record = model.train(
        [v for k, v in paths.items() if k.startswith("feature_")] or [paths["x"]],
        paths["y"],
        paths["sp"],
        paths["model"],
        metadata,
        args.epochs,
        args.resume,
        hidden_param=args.hidden_param,
        learn_options=args.learn_options,
        min_delta=args.min_delta,
        patience=args.patience,
        batch_size=args.batch_size,
    )
    if "predictions" in paths:
        record["prediction"] = model.predict(
            paths["model"],
            paths["sp"],
            paths["basis"],
            paths["predictions"],
            args.prompt,
        )
    return record
