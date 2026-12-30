"""Shared inputs, method IDs and experiment manifest."""
import os
import sys
import json
import hashlib
from pathlib import Path
from itertools import product

os.environ["OPENBLAS_NUM_THREADS"]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"df"))
import numpy as np
from prepare import BASE,SRC,OUT as DF,SEED,MODES,write_csv,unit,spherical
from engine import SPLITS,sections
from run import load
from report import read

ROOT=BASE/"ktf_rotation"
MODELS=ROOT/"models"
SLOTS=ROOT/"slots"
METHODS=("R01","R02","R03-A","R03-B","R03-C","R03-D","R04","R05",
         "R06-A","R06-B","R06-C","R06-D","R07","R08")
NORMS=("PCE","Unit")
PARTS=sorted(set(sum(SPLITS.values(),())))
WIDTH=128


def plan():
    return [dict(condition="-".join((mode,v,code,norm)),mode=mode,split=v,method=code,norm=norm)
            for mode,v,code,norm in product(MODES,SPLITS,METHODS,NORMS)]


def prepare():
    MODELS.mkdir(parents=True,exist_ok=True)
    SLOTS.mkdir(exist_ok=True)
    cfg=json.loads((DF/"config.json").read_text())
    for file,sha in cfg["sha256"].items():
        if hashlib.sha256((SRC/file).read_bytes()).hexdigest()!=sha:
            raise ValueError(file)
    prior=BASE/"df_02"
    for file in ("splits/keys.json","splits/Raw.npz","splits/Clean.npz","models/idf.npy"):
        if (DF/file).read_bytes()!=(prior/file).read_bytes():
            raise ValueError(file)
    pce=np.load(SRC/"A05.table.npy").astype(float)
    idf=np.load(DF/"models/idf.npy")
    raw=load(DF/"splits/Raw.npz")
    docs=np.split(raw["ids"],raw["offsets"][1:-1])
    freq=np.bincount(np.concatenate([np.unique(d) for d in docs]),minlength=len(pce))
    np.testing.assert_array_equal(idf,1+np.log((1+len(docs))/(1+freq)))
    direction=unit(pce)
    for k in (8,16,32,64,128):
        if k==32:
            centers,steps=spherical(direction[freq>0],k)
            hard=(direction@centers.T).argmax(1)
        else:
            old=load((DF if k<32 else prior)/f"models/k{k}.npz")
            centers,hard=old["centers"],old["hard"]
            np.testing.assert_array_equal(hard,(direction@centers.T).argmax(1))
        np.savez(MODELS/f"k{k}.npz",centers=centers,hard=hard)
    # Fixed random lookups, indexed by vocabulary ID, shared across all documents.
    g1,g2,g3=[np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(3)]
    h=g1.integers(0,WIDTH,size=len(pce))
    h2=(h+g2.integers(1,WIDTH,size=len(pce)))%WIDTH
    np.save(MODELS/"hash.npy",np.stack([h,h2]))
    u=g3.random((len(pce),WIDTH))
    np.save(MODELS/"race.npy",-np.log(np.maximum(u,np.finfo(float).tiny)))
    cfg.pop("models")
    cfg.update(input=str(DF),slots=WIDTH,cluster_sizes=[8,16,32,64,128],methods=METHODS)
    (ROOT/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    write_csv(ROOT/"conditions.csv",plan())


if __name__=="__main__":
    prepare()
