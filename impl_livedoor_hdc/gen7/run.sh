#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export GEN7_ROOT="${GEN7_ROOT:-$PWD/_ex_data/impl_livedoor_hdc/gen7}"
export GEN7_DB="${GEN7_DB:-$PWD/data/livedoor.sqlite3}"
export PYTHONUNBUFFERED=1
mkdir -p "$GEN7_ROOT"
exec 9>"$GEN7_ROOT/.lock"
flock -n 9 || { echo "Gen7 already running"; exit 1; }
stage() {
    echo "$(date -Is) $*"
    python impl_livedoor_hdc/gen7/runner.py "$@"
}
{
    python -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "GPU unavailable"'
    stage prepare
    for name in G7-REF G7-A G7-B G7-C G7-D G7-E; do
        stage train "$name"
        stage sample "$name"
    done
    stage summarize
    echo "Gen7 complete"
} 2>&1 | tee -a "$GEN7_ROOT/run.log"
