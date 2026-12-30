from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[4] / "_data/impl_tsf/verifications"
OUT = BASE / "pce_recovery"
CORPORA = ("chabsa", "livedoor")
SEED = 42


def unit(x):
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    return x / np.where(norm==0,1,norm)


def representations(table):
    return {"R01":table[:,:3], "R02":table[:,3:], "R03":table,
            "R04":unit(table), "R05":unit(table.reshape(-1,3,3)).reshape(-1,9)}


def bands(freq):
    order = np.argsort(-freq,kind="stable")
    groups = {"all":np.arange(len(freq)), "observed":order[freq[order]>0]}
    for name,part in zip(("0-1%","1-10%","10-50%","50-100%"),
                         np.split(order,[len(freq)//100,len(freq)//10,len(freq)//2])):
        groups[name] = part
    groups["unused"] = order[freq[order]==0]
    return groups
