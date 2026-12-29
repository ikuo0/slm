set -eu
export PYTHON=/tmp/hdc-gpu/bin/python PYTHONPATH="$PWD/../../src" PYTHONUNBUFFERED=1
for w in 512 1024; do
 id=N$w
 date
 echo "$id"
 bash ../../src/batch/run_all.sh --vocab-size 24576 --seed 42 --hidden-param "$w,relu" --hidden-param "$w,relu" --training-options=Orthogonal --batch-size 4096 --epochs 30 --min-delta 0.0001 --patience 10 --weight inverse --hdc-dim 0 --output-directory "$PWD/$id" >"$id.log" 2>&1
 "$PYTHON" generate.py "$id" >"$id.generate.log" 2>&1
 "$PYTHON" analyze.py
done
