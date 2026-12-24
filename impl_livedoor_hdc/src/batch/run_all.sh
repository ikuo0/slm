#!/usr/bin/env bash
set -eu
# HDC なし: run_all.sh --training-options="LSUV,LayerNormalization" --hdc-dim 0 --output-directory impl_livedoor_hdc/_data/hdc0
# HDC の指定例: run_all.sh --training-options="LSUV,LayerNormalization" --hdc-dim 4000 --hdc-context-length 1000
# 隠れ層の指定例: run_all.sh --training-options="LSUV,LayerNormalization" --hidden-param 512,relu --hidden-param 256,elu
# 正規化と Dropout の例: run_all.sh --hdc-dim 0 --training-options="LSUV,LayerNormalization,Dropout=0.1"
# 早期終了の指定例: run_all.sh --training-options="LSUV,LayerNormalization" --batch-size 1024 --epochs 100 --min-delta 0.0001 --patience 10
# バッチサイズを変更して再開: run_all.sh --resume --batch-size 1024
src="$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" exec "${PYTHON:-python}" -m pipelines.SR8000 "$@"
