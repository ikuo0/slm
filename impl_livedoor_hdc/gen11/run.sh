#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export OPENBLAS_NUM_THREADS=6
export GEN11_ROOT="${GEN11_ROOT:-$PWD/_ex_data/impl_livedoor_hdc/gen11}"
if [[ ${SMOKE:-0} == 1 ]]; then export GEN11_ROOT="${GEN11_ROOT}-smoke"; fi
mkdir -p "$GEN11_ROOT"
exec 9>"$GEN11_ROOT/.lock"
flock -n 9 || exit 1
exec > >(tee -a "$GEN11_ROOT/run.log") 2>&1
stage() {
    python -u -m gen11.runner "$@"
}
train_stage() {
    if [[ -n ${BATCH:-} ]]; then
        stage train
        return
    fi
    for batch in 512 256 128; do
        if BATCH="$batch" stage train; then
            return 0
        else
            rc=$?
            if (( rc != 75 )); then return "$rc"; fi
        fi
    done
    return 75
}
if [[ $# == 1 && $1 == train ]]; then
    train_stage
elif (( $# )); then
    stage "$@"
else
    stage cache
    train_stage
    stage sample
    stage summary
fi
