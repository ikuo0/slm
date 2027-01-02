#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base="$PWD/_ex_data/impl_livedoor_hdc/gen10"
export GEN10_ROOT="${base}-residual" GPU_MIB=3072 BATCH=4096 SMOKE=0
cache="$PWD/tmp/gen10_laptop/residual-cache"
mkdir "$GEN10_ROOT"
mkdir "$GEN10_ROOT/INT8"
mkdir -p "$cache"
for split in train valid; do
    mkdir "$cache/$split"
    ln -s "$cache/$split" "$GEN10_ROOT/INT8/$split"
done
cp -r "$base/shared" "$GEN10_ROOT/"
cp "$base"/{train,valid,recent}.npz "$GEN10_ROOT/"
python - "$base" "$GEN10_ROOT" <<'PY'
import json,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
settings=json.loads((src/'settings.json').read_text())
assert settings==dict(smoke=False,batch=4096,epochs=30)
settings['past_skip']=256
(dst/'settings.json').write_text(json.dumps(settings,indent=2))
print('INT8 past components 257-4352, no IDF',flush=True)
PY
for stage in past cache train clean sample; do
    echo "$(date -Is) $stage"
    if [[ $stage == past ]]; then
        bash impl_livedoor_hdc/gen10/run.sh past
    else
        bash impl_livedoor_hdc/gen10/run.sh "$stage" INT8
    fi
done
python impl_livedoor_hdc/gen10/compare_residual.py "$base" "$GEN10_ROOT"
echo "Gen10 residual complete"
