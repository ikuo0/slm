"""従来の python -m pipelines.run SR???? 形式を受け付ける。"""

from __future__ import annotations

import argparse
from importlib import import_module
from .common import STAGES, main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=[*STAGES, "SR8000"])
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    main(args.stage, import_module("." + args.stage, __package__).run, args.options)
