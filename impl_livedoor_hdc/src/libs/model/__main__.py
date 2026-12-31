"""入出力をファイルで指定する単体コマンド。"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import (
    add_top_n_option,
    add_generation_options,
    add_training_options,
    generate,
    predict,
    train,
)

parser = argparse.ArgumentParser()
commands = parser.add_subparsers(required=True)
training = commands.add_parser("train")
training.set_defaults(func=train)
add_training_options(training)
training.add_argument("--feature", dest="xfeats", action="append", type=Path,
                      help="入力列の順に繰り返し指定する .npy / .npz")
training_files = ("input-y", "input-sp", "output-model")
for name in training_files:
    training.add_argument("--" + name, type=Path)
training.add_argument("--output-metadata", type=Path, required=True)
for name, func, output in (
    ("predict", predict, "output-predictions"),
    ("generate", generate, "output-text"),
):
    inference = commands.add_parser(name)
    inference.set_defaults(func=func)
    if func is generate:
        add_generation_options(inference)
    else:
        add_top_n_option(inference, default=5)
    for option in ("input-model", "input-sp", "input-basis", output):
        inference.add_argument("--" + option, type=Path, required=True)
    inference.add_argument("--prompt", required=True)
args = vars(parser.parse_args())
func = args.pop("func")
if (
    func is train
    and not args["resume"]
    and (not args["xfeats"] or any(args[name.replace("-", "_")] is None for name in training_files))
):
    parser.error("新規学習には X、Y、SentencePiece、モデル保存先が必要です")
print(func(**args))
