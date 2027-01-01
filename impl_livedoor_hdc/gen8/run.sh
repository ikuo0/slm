#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src:$PWD/impl_livedoor_hdc"
export TF_FORCE_GPU_ALLOW_GROWTH=true
python -u impl_livedoor_hdc/gen8/runner.py "$@"
