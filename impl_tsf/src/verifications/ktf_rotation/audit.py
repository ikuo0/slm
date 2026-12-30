"""Check all ranking exports and independently recompute one query per condition."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from common import DF,ROOT,SRC,SLOTS,METHODS,SPLITS,load,np,plan,unit,read
from engine import metrics


def check(r, output=ROOT, slot_dir=SLOTS, methods=METHODS):
    keys=json.loads((DF/"splits/keys.json").read_text())
    mode,v,m,norm=(r[k] for k in ("mode","split","method","norm"))
    folder=output/mode/v/(m+"_"+norm)
    assert (folder/"top10.md").read_text().count("\n## ")==10
    n=len(keys)
    assert n==int(r["n"]) and 9*int(r.get("width",128))==int(r["dim"])
    # Reconstruct without using main.vectors or engine.search.
    qpart,dpart=SPLITS[v]
    table=np.load(SRC/"A05.table.npy").astype(float)
    if norm=="Unit":
        table=unit(table)
    table=np.vstack((table,np.zeros(9)))
    def layout(part):
        return np.load(slot_dir/f"{mode}-{part}.npy",mmap_mode="r")[methods.index(m)]
    idx=42
    q=table[layout(qpart)[idx]].ravel()
    d=table[layout(dpart)].reshape(n,-1)
    dot=(d @ q)/(np.linalg.norm(q)*np.linalg.norm(d,axis=1))
    sample=np.argsort(-np.round(dot,10),kind="stable")
    rows=[]
    with (folder/"ranks.csv").open(encoding="utf-8-sig",newline="") as f:
        for i,row in enumerate(csv.DictReader(f)):
            assert keys[i]==row["article"]
            rank=int(row["rank"])
            ids=[row[f"id{j}"] for j in range(1,11)]
            values=[float(row[f"score{j}"]) for j in range(1,11)]
            assert len(set(ids))==10 and 1<=rank<=n
            assert list(zip(values,ids))==sorted(zip(values,ids),key=lambda p:(-p[0],p[1]))
            assert (keys[i] in ids)==(rank<=10)
            if rank<=10:
                assert ids[rank-1]==keys[i] and values[rank-1]==float(row["score"])
            if i==idx:
                assert ids==[keys[j] for j in sample[:10]]
                assert sample[rank-1]==i
                np.testing.assert_allclose(values,dot[sample[:10]],rtol=0,atol=6e-11)
            if v=="V01":
                assert int(row["higher"])==0 and float(row["score"])==1
            assert float(row["rr"])==1/rank
            rows.append(dict(rank=rank,rr=1/rank,ties=int(row["ties"]),higher=int(row["higher"])))
    assert len(rows)==n
    for name,value in metrics(rows).items():
        np.testing.assert_allclose(value,float(r[name]),atol=1e-12,rtol=0)
    return n


if __name__=="__main__":
    summary=read(ROOT/"summary.csv")
    assert len(summary)==336
    assert {r["condition"] for r in summary}=={r["condition"] for r in plan()}
    with ProcessPoolExecutor(max_workers=6) as pool:
        total=sum(pool.map(check,summary))
    print("Verified",len(summary),"conditions,",total,"queries")
