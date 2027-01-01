#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export PYTHONUNBUFFERED=1
root=_ex_data/impl_dwbow_sh
mkdir -p "$root"
exec 9>"$root/.lock"
flock -n 9 || exit 1
for stage in prepare train sample; do
    python impl_dwbow_sh/run.py "$stage" "${1:?select one case}" 2>&1 | tee -a "$root/run.log"
done
