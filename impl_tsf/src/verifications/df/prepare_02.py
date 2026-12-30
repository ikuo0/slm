"""Check the previous run's inputs before fitting the two larger codebooks."""
import hashlib
import json
import os
import shutil

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from prepare import SRC, OUT, models

DEST = OUT.with_name("df_02")


def prepare():
    config = json.loads((OUT/"config.json").read_text())
    for file, digest in config["sha256"].items():
        if hashlib.sha256((SRC/file).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Changed source: {file}")
    (DEST/"models").mkdir(parents=True,exist_ok=True)
    shutil.copytree(OUT/"splits",DEST/"splits",dirs_exist_ok=True)
    shutil.copyfile(OUT/"documents.csv",DEST/"documents.csv")
    with np.load(DEST/"splits/Raw.npz") as f:
        raw = np.split(f["ids"], f["offsets"][1:-1])
    assert len(raw)==config["n"]
    config["models"]=models(raw,np.load(SRC/"A05.table.npy").astype(float),DEST,(64,128))
    np.testing.assert_array_equal(np.load(DEST/"models/idf.npy"),np.load(OUT/"models/idf.npy"))
    config.update(parent=str(OUT),block=256,blas_threads=1)
    (DEST/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))


if __name__=="__main__":
    prepare()
