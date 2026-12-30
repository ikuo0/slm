"""DF14–DF29. Run each pair of length conditions on identical content features."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from engine import SPLITS, sections, aggregate, counts, normalize, search, metrics
from prepare import SRC, write_csv
from prepare_02 import DEST, prepare
from report import read
from run import load, save

PLAN=Path(__file__).with_name("conditions_02.csv")


def pairs():
    groups={}
    for r in read(PLAN):
        key=tuple(r[k] for k in ("mode","split","assignment","k","idf"))
        assert r["condition"]=="-".join((r["mode"],r["split"],r["method"]))
        groups.setdefault(key,{})[int(r["log_length"])]=r
    assert len(groups)==96
    return [(g[0],g[1]) for g in groups.values()]


def build(seq,pce,weights,keys):
    x=aggregate(counts(seq,len(pce)),pce,weights)
    invalid=normalize(x,keys)
    length=np.log1p([len(s) for s in seq])
    length[invalid]=0
    return x,length


def trial(pair):
    row=pair[0]
    mode,v,k=row["mode"],row["split"],int(row["k"])
    keys=json.loads((DEST/"splits/keys.json").read_text())
    config=json.loads((DEST/"config.json").read_text())
    corpus=load(DEST/"splits"/f"{mode}.npz")
    left,right=SPLITS[v]
    qs=sections(corpus,left)
    ds=qs if left==right else sections(corpus,right)
    pce=np.load(SRC/"A05.table.npy").astype(float)
    model=load(DEST/f"models/k{k}.npz")
    idf=np.load(DEST/"models/idf.npy")
    start=perf_counter()
    if int(row["idf"]):
        pce *= idf[:,None]
    weights=np.eye(k)[model["hard"]] if row["assignment"]=="Hard" else model["soft"]
    x,l=build(qs,pce,weights,keys)
    y,m=(x,l) if qs is ds else build(ds,pce,weights,keys)
    build_time=perf_counter()-start
    rows=[]
    for length,condition in enumerate(pair):
        begin=perf_counter()
        q=np.column_stack((x,l)) if length else x.copy()
        d=q if x is y else (np.column_stack((y,m)) if length else y.copy())
        assert q.shape==(config["n"],int(condition["dim"]))
        built=perf_counter()
        results=list(search(q,d,keys))
        end=perf_counter()
        if v=="V01" and any(r["score"] is not None and
                             (abs(r["score"]-1)>1e-5 or r["higher"]) for r in results):
            raise ValueError(condition)
        folder=DEST/mode/v/condition["method"]
        save(folder,keys,results,config["samples"],qs,ds)
        rows.append(dict(**condition,n=len(keys),**metrics(results),
                         build_s=build_time+(built-begin),search_s=end-built,
                         query_bytes=q.nbytes,candidate_bytes=d.nbytes,
                         total_bytes=q.nbytes+(0 if q is d else d.nbytes)))
        print(condition["condition"],round(rows[-1]["mrr"],6),flush=True)
    write_csv(DEST/mode/v/row["method"]/"pair.csv",rows)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse",action="store_true")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if not args.reuse:
        prepare()
    config=json.loads((DEST/"config.json").read_text())
    config.update(workers=args.workers)
    (DEST/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))
    jobs=sorted(pairs(),key=lambda pair:pair[0]["split"]!="V04")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[row for group in pool.map(trial,jobs) for row in group]
    write_csv(DEST/"summary.csv",sorted(rows,key=lambda r:r["condition"]))


if __name__=="__main__":
    main()
