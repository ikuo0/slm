"""モデルの学習と次トークン推定。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from libs import model


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    record = model.train(
        paths["x"],
        paths["y"],
        paths["sp"],
        paths["model"],
        metadata,
        args.epochs,
        args.resume,
        hidden_param=args.hidden_param,
        learn_options=args.learn_options,
        learning_rate=args.learning_rate,
        beta_1=args.beta_1,
        beta_2=args.beta_2,
        precision=args.precision,
        log_optimizer_stats=args.log_optimizer_stats,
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
