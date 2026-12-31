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
            feature_shards=args.feature_shards,
            length_hash16=args.length_hash16,
            length_var6=args.length_var6,
            length_ratio6=args.length_ratio6,
            recent_feature=args.recent_feature,
            past_feature=args.past_feature,
            recent_length=args.recent_length,
            past_length=args.past_length,
            past_weight=args.past_weight,
            past_scale=args.past_scale,
            past_floor=args.past_floor,
            joint_l2=args.joint_l2,
            recent_normalize=args.recent_normalize,
            recent_normalize_factor=args.recent_normalize_factor,
            recent_transform=args.recent_transform,
            recent_transform_factor=args.recent_transform_factor,
            past_normalize=args.past_normalize,
            past_normalize_factor=args.past_normalize_factor,
            past_transform=args.past_transform,
            past_transform_factor=args.past_transform_factor,
            projection_dim=args.projection_dim,
            weight=args.weight,
            seed=args.seed,
            hdc_dim=args.hdc_dim,
            hdc_context_length=args.hdc_context_length,
        )
    }
