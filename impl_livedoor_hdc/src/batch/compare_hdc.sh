#!/usr/bin/env bash
# 同一トークン列から4条件を学習し、生成結果を比較する。
set -euo pipefail
src="$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python}"
base="${1:-$src/../_data/compare_hdc}"
db="${INPUT_DB:-$src/../../_data/impl_preprocessing/texts.sqlite3}"
prompt="${PROMPT-当社の売上高は}"
mkdir -p "$base"
run=$(mktemp -d "$base/run-XXXXXX")
echo "出力先 $run"
"$python_bin" -m pipelines.SR1000 --output-directory "$run" --input-db "$db" --vocab-size 4096
echo 'hdc_dim,epochs,loss,accuracy,samples,eos,eos_percent,mean_tokens' > "$run/results.csv"
for dim in 0 1000 2000 4000; do
  dir="$run/hdc$dim"
  echo "HDC $dim"
  "$python_bin" -m pipelines.SR1100 --output-directory "$dir" \
    --input-context-file "$run/SR1000/context.json" --weight inverse --seed 42 \
    --hdc-dim "$dim" --hdc-context-length 1000
  "$python_bin" -m pipelines.SR2000 --training-options="LSUV,LayerNormalization" --output-directory "$dir" \
    --hidden-param 256,relu --hidden-param 256,relu --batch-size "${BATCH_SIZE:-8192}" \
    --epochs "${EPOCHS:-100}" --min-delta 0.0001 --patience 10 --prompt "$prompt"
  "$python_bin" -m pipelines.SR8100 --output-directory "$dir" --prompt "$prompt" \
    --num-sample "${NUM_SAMPLE:-100}" --prob-power 2.0 --seed 20261222 > /dev/null
  "$python_bin" - "$dir" "$dim" <<'PY' | tee -a "$run/results.csv"
import json, sys, statistics
from pathlib import Path
base = Path(sys.argv[1])
history = json.loads((base / 'SR2000/metadata.json').read_text())['history']
samples = json.loads((base / 'SR8100/metadata.json').read_text())['stats']['samples']
eos = sum(s['stop_reason'] == 'eos' for s in samples)
print(sys.argv[2], len(history), history[-1]['loss'], history[-1]['accuracy'],
      len(samples), eos, 100*eos/len(samples), statistics.mean(s['total_tokens'] for s in samples), sep=',')
PY
done
echo "$run/results.csv"
