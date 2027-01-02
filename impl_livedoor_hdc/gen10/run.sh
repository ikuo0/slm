#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export OPENBLAS_NUM_THREADS=6
export GEN10_ROOT="${GEN10_ROOT:-$PWD/_ex_data/impl_livedoor_hdc/gen10}"
if [[ ${SMOKE:-0} == 1 ]]; then export GEN10_ROOT="${GEN10_ROOT}-smoke"; fi
mkdir -p "$GEN10_ROOT"
exec 9>"$GEN10_ROOT/.lock"
flock -n 9 || exit 1
exec > >(tee -a "$GEN10_ROOT/run.log") 2>&1
stage() {
    python -u impl_livedoor_hdc/gen10/runner.py "$@"
}
if (( $# )); then
    stage "$@"
else
    stage prepare
    stage recent
    stage past
    for mode in FP16 INT8; do
        stage cache "$mode"
        stage train "$mode"
        stage clean "$mode"
    done
    stage summary
    for mode in FP16 INT8; do
        stage sample "$mode"
    done
fi
