#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export OPENBLAS_NUM_THREADS=6
stage() {
    python -u impl_livedoor_hdc/gen9/runner.py "$@"
}
if (( $# )); then
    stage "$@"
else
    stage prepare
    stage recent
    stage past
    for mode in PCA SVD; do
        stage cache "$mode"
        stage train "$mode"
        stage clean "$mode"
    done
fi
