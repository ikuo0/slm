"""Run retrieval; use the same search and CSV writer as the DF experiments."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
from common import (DF,ROOT,SRC,SLOTS,METHODS,MODES,PARTS,SPLITS,WIDTH,
                    load,np,plan,prepare,sections,unit,write_csv)
from layouts import build,compile_selector
from engine import search,metrics
from run import save
from report import read


def vectors(layout,table):
    # The last row is an all-zero sentinel for slot -1.
    return table[layout].reshape(len(layout),-1)


def trial(row, output=ROOT, slot_dir=SLOTS, methods=METHODS):
    mode,v,code,norm=(row[k] for k in ("mode","split","method","norm"))
    path=output/mode/v/f"{code}_{norm}"
    keys=json.loads((DF/"splits/keys.json").read_text())
    cfg=json.loads((ROOT/"config.json").read_text())
    left,right=SPLITS[v]
    ids=load(DF/f"splits/{mode}.npz")
    qs=sections(ids,left)
    ds=qs if left==right else sections(ids,right)
    p=np.load(SRC/"A05.table.npy").astype(float)
    table=np.vstack((unit(p) if norm=="Unit" else p,np.zeros(9)))
    def slots(part):
        return np.load(slot_dir/f"{mode}-{part}.npy",mmap_mode="r")[methods.index(code)]
    a=slots(left)
    b=a if left==right else slots(right)
    start=perf_counter()
    q=vectors(a,table)
    d=q if a is b else vectors(b,table)
    built=perf_counter()
    results=list(search(q,d,keys))
    end=perf_counter()
    assert q.shape==(len(keys),9*int(row.get("width",WIDTH))) and len(results)==len(keys)
    if v=="V01":
        assert all(r["score"]==1 and r["higher"]==0 for r in results)
    save(path,keys,results,cfg["samples"],qs,ds)
    result=dict(**row,n=len(results),dim=q.shape[1],**metrics(results),
                filled_query=float((a>=0).sum(1).mean()),filled_candidate=float((b>=0).sum(1).mean()),
                build_s=built-start,search_s=end-built,total_bytes=q.nbytes+(0 if q is d else d.nbytes))
    write_csv(path/"metrics.csv",[result])
    print(row["condition"],round(result["mrr"],6),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--reuse-layouts",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Continue an interrupted run on unchanged inputs")
    args=parser.parse_args()
    if not (args.reuse_layouts or args.resume):
        prepare()
        compile_selector()
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:
            list(pool.map(build,product(MODES,PARTS)))
    config=json.loads((ROOT/"config.json").read_text())
    config.update(workers=args.workers,blas_threads=1)
    (ROOT/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))
    todo=[]
    rows=[]
    for r in plan():
        path=ROOT/r["mode"]/r["split"]/(r["method"]+"_"+r["norm"])
        if args.resume and (path/"metrics.csv").exists():
            rows.extend(read(path/"metrics.csv"))
        else:
            todo.append(r)
    todo.sort(key=lambda r:(r["split"]!="V04",r["mode"]!="Clean",r["split"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(trial,todo))
    write_csv(ROOT/"summary.csv",sorted(rows,key=lambda r:r["condition"]))
