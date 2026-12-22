"""入出力をファイルで指定する単体コマンド。"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import run

parser = argparse.ArgumentParser()
for name in ("input-db", "output-tokens", "output-sp"):
    parser.add_argument("--" + name, type=Path, required=True)
parser.add_argument("--vocab-size", type=int, default=4096)
print(run(**vars(parser.parse_args())))
