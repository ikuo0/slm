#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src" PYTHONUNBUFFERED=1
base=$PWD/_ex_data/impl_livedoor_hdc
out=$base/sampling/P5-A
mkdir -p "$out"
if [[ ! -f $out/SR1100/metadata.json ]]; then
 python -m pipelines.SR1100 --output-directory "$out" --input-context-file "$base/gen6_test/shards-1/shared/SR1000/context.json" --recent-feature sum --weight inverse --recent-length 32 --past-feature sum --past-length all --past-transform log1p --past-transform-factor 0.5 --seed 42 --feature-shards 1
fi
resume=()
if [[ -f $out/SR2000/metadata.json ]]; then resume=(--resume); fi
python -m pipelines.SR2000 --output-directory "$out" "${resume[@]}" --gpu-memory-mib "${GPU_MIB:-7168}" --training-options=Orthogonal --hidden-param 1024,relu --hidden-param 1024,relu --batch-size 4096 --epochs 30 --min-delta 0.0001 --patience 31 --prompt ""
python impl_livedoor_hdc/experiment_scripts/sampling/run.py P5-A
