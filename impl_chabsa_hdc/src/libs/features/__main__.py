"""入出力をファイルで指定する単体コマンド。"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import add_feature_options, run

parser = argparse.ArgumentParser()
for name in ("input-tokens", "output-x", "output-y", "output-basis"):
    parser.add_argument("--" + name, type=Path, required=True)
add_feature_options(parser)
print(run(**vars(parser.parse_args())))
