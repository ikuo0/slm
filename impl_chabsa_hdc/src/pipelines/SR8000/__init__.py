"""各工程を仕様書の順に呼び出す。"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from .. import SR0000, SR1000, SR1100, SR2000
from ..common import execute


def run(args: Namespace, paths: dict[str, Path], metadata: Path) -> dict:
    if not args.resume:
        execute("SR0000", SR0000.run, args, paths)
        execute("SR1000", SR1000.run, args, paths)
        execute("SR1100", SR1100.run, args, paths)
    execute("SR2000", SR2000.run, args, paths)
    return {}
