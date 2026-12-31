#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/impl_livedoor_hdc/src" PYTHONUNBUFFERED=1
python impl_livedoor_hdc/experiment_scripts/sampling/run.py G6-RATIO6
