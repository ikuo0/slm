"""前処理済み SQLite をそのまま引き継ぐ。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    # DB のファイル情報は共通処理で記録する。
    return {}
