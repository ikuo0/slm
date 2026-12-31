#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src" PYTHONUNBUFFERED=1
py=${PYTHON:-python}
root=${GEN5_ROOT:-"$PWD/_ex_data/impl_livedoor_hdc/gen5_test"}
db=${GEN5_DB:-"$PWD/_data/impl_preprocessing/texts.sqlite3"}
gpu=${GPU_MIB:-7168}
action=${1:-all}
case "$action" in
  all|prepare|train|generate) ;;
  *) echo "Usage: bash run.sh [all|prepare|train|generate] [1000|2000|4000|hash16|var6|ratio6]" >&2; exit 2;;
esac
widths=(1000 2000 4000)
extra=()
extra_dim=0
shards=${FEATURE_SHARDS:-100}
if [[ ${2:-} == hash16 || ${2:-} == var6 || ${2:-} == ratio6 ]]; then
  widths=(4000)
  shards=${FEATURE_SHARDS:-1}
  root=${GEN6_ROOT:-"$PWD/_ex_data/impl_livedoor_hdc/gen6_test/shards-$shards"}
  extra=("--length-$2")
  case "$2" in hash16) extra_dim=16;; var6|ratio6) extra_dim=6;; esac
elif [[ $# -gt 1 ]]; then
  case "$2" in 1000|2000|4000) widths=("$2");; *) exit 2;; esac
fi
mkdir -p "$root"
stage() {
  local name=$1 out=$2
  shift 2
  echo "$(date -Is) $out $name"
  "$py" -m "pipelines.$name" --output-directory "$out" "$@" 2>&1 | tee -a "$out/$name.log"
}
shared="$root/shared"
mkdir -p "$shared"
if [[ ! -f "$shared/SR1000/metadata.json" ]]; then
  [[ "$action" == all || "$action" == prepare ]] || exit 1
  stage SR1000 "$shared" --input-db "$db" --vocab-size 24576
fi
"$py" - "$shared/SR1000/metadata.json" <<'PY'
import json,sys
stats=json.load(open(sys.argv[1]))["stats"]
if stats["documents"]!=7367 or stats["vocab"]!=24576:
    raise SystemExit(f"Unexpected Gen5 data: {stats}")
print(stats)
PY
for width in "${widths[@]}"; do
  out="$root/G5-$width"
  if (( ${#extra[@]} )); then out="$root/G6-${2^^}"; fi
  mkdir -p "$out"
  if [[ ! -f "$out/SR1100/metadata.json" ]]; then
    [[ "$action" == all || "$action" == prepare ]] || exit 1
    stage SR1100 "$out" --input-context-file "$shared/SR1000/context.json" \
      --recent-feature sum --weight inverse --recent-length 32 \
      --past-feature "tfidf$width" --past-length all --past-normalize l2 \
      --seed 42 --feature-shards "$shards" "${extra[@]}"
  fi
  "$py" - "$out/SR1100/metadata.json" "$shards" "$extra_dim" "$width" "${2:-}" <<PY
import json,sys
stats=json.load(open(sys.argv[1]))["stats"]
if (stats["feature_shards"] != int(sys.argv[2])
    or (int(sys.argv[3]) and not stats.get("length_" + sys.argv[5]))
    or stats["dimensions"] != 24576 + int(sys.argv[4]) + int(sys.argv[3])
    or stats["samples"] != 4519023):
    raise SystemExit(f"Unexpected features, check output directory: {stats}")
PY
  if [[ "$action" == train || "$action" == all ]]; then
    resume=()
    if [[ -f "$out/SR2000/metadata.json" ]]; then resume=(--resume); fi
    stage SR2000 "$out" "${resume[@]}" --gpu-memory-mib "$gpu" \
      --training-options=Orthogonal --hidden-param 1024,relu --hidden-param 1024,relu \
      --batch-size 4096 --epochs 30 --min-delta 0.0001 --patience 31 --prompt ""
  fi
  if [[ "$action" == generate || "$action" == all ]]; then
    if [[ ! -f "$out/SR8100/metadata.json" ]]; then
      stage SR8100 "$out" --gpu-memory-mib "$gpu" --prompt "" --num-sample 100 \
        --seed 20261222 --prob-power 2 --max-tokens 6452
    fi
  fi
done
if [[ "$action" == all && ${#widths[@]} == 3 ]]; then
  GEN5_ROOT="$root" "$py" impl_livedoor_hdc/experiment_scripts/gen5_test/summary.py
fi
