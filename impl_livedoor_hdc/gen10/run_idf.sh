#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base="$PWD/_ex_data/impl_livedoor_hdc/gen10"
export GEN10_ROOT="${base}-idf" GPU_MIB=3072 BATCH=4096 SMOKE=0
cache="$PWD/tmp/gen10_laptop/idf-cache"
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
import numpy as np
src,dst=map(Path,sys.argv[1:])
settings=json.loads((src/'settings.json').read_text())
assert settings==dict(smoke=False,batch=4096,epochs=30)
with np.load(dst/'train.npz') as data:
    ids=data['tokens']
    starts=np.flatnonzero(data['lengths']==0)
    df=np.zeros(24576, dtype=np.int64)
    for doc in np.split(ids,starts[1:]):
        df[np.unique(doc[:-1])]+=1
    assert len(starts)==6630
    np.testing.assert_allclose(np.load(dst/'shared/idf.npy'),1+np.log(6631/(1+df)),rtol=1e-7)
settings['past_idf']=True
(dst/'settings.json').write_text(json.dumps(settings,indent=2))
print('IDF verified against 6630 training articles',flush=True)
PY
for stage in past cache train clean sample; do
    echo "$(date -Is) $stage"
    if [[ $stage == past ]]; then
        bash impl_livedoor_hdc/gen10/run.sh past
    else
        bash impl_livedoor_hdc/gen10/run.sh "$stage" INT8
    fi
done
python impl_livedoor_hdc/gen10/compare_idf.py "$base" "$GEN10_ROOT"
echo "Gen10 IDF complete"
