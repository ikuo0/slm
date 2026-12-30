"""Audit both local SD+T runs with the existing DF rank verifier."""

import shutil
from run_02 import PLAN, DEST as OLD
from run_local import DEST
from verify import verify

if __name__ == "__main__":
    (DEST / "splits").mkdir(exist_ok=True)
    shutil.copyfile(OLD / "splits/keys.json", DEST / "splits/keys.json")
    verify(DEST, PLAN)
