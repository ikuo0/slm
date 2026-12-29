set -eu
export PYTHONPATH="$(realpath ../../../src)"
export PATH=/tmp/hdc-gpu/bin:$PATH
export PYTHONUNBUFFERED=1
until test -s SR1100/metadata.json; do sleep 3; done
python pack.py
python train.py
python eos_6452/run.py >eos_6452/run.log 2>&1
python compare.py >comparison.txt
echo DONE
