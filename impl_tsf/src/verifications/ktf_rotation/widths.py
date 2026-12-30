"""R09: expand both the selection limit and the fixed hash width."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from common import (DF,ROOT,MODELS,MODES,PARTS,NORMS,SPLITS,SEED,
                    np,load,sections,write_csv,read)
from main import trial
from audit import check

OUT=ROOT/"mix_widths"
WIDTHS=(256,512)


def hash_tables():
    prev=np.load(MODELS/"hash.npy")[0]
    rng=np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
    fine=rng.integers(0,512,size=len(prev))
    np.testing.assert_array_equal(fine//4,prev)
    return {128:prev,256:fine//2,512:fine}


def select(ids,h,width):
    buckets,first=np.unique(h[ids[:width]],return_index=True)
    out=np.full(width,-1,dtype=np.int16)
    out[buckets]=ids[first]
    return out


def build(job):
    mode,part=job
    docs=sections(load(DF/f"splits/{mode}.npz"),part)
    idf=np.load(DF/"models/idf.npy")
    hashes=hash_tables()
    outputs={w:np.empty((len(docs),w),np.int16) for w in hashes}
    counts=np.empty(len(docs),int)
    for i,doc in enumerate(docs):
        ids,tf=np.unique(doc,return_counts=True)
        rank=ids[np.lexsort((ids,-tf*idf[ids]))]
        counts[i]=len(ids)
        for w,h in hashes.items():
            outputs[w][i]=select(rank,h,w)
    np.testing.assert_array_equal(outputs[128],np.load(ROOT/f"mix/slots/{mode}-{part}.npy")[0])
    rows=[]
    for w,a in outputs.items():
        if w in WIDTHS:
            np.save(OUT/str(w)/"slots"/f"{mode}-{part}.npy",a[None])
        selected=np.minimum(counts,w)
        filled=(a>=0).sum(1)
        if w>128:
            assert np.all(filled>=prev)
        prev=filled
        rows.append(dict(mode=mode,part=part,width=w,selected=selected.mean(),
                         kept=filled.mean(),lost=(selected-filled).mean(),
                         fraction_over_limit=(counts>w).mean()))
    return rows


def run(row):
    folder=OUT/str(row["width"])
    return trial(row,folder,folder/"slots",("R09",))


def validate(row):
    folder=OUT/str(row["width"])
    return check(row,folder,folder/"slots",("R09",))


if __name__=="__main__":
    for w,h in hash_tables().items():
        if w in WIDTHS:
            (OUT/str(w)/"slots").mkdir(parents=True,exist_ok=True)
            np.save(OUT/str(w)/"hash.npy",h)
    jobs=[dict(condition=f"{mode}-{v}-R09-{w}-{norm}",mode=mode,split=v,
               method="R09",norm=norm,width=w)
          for v,mode,w,norm in product(SPLITS,MODES,WIDTHS,NORMS)]
    jobs.sort(key=lambda r:r["split"]!="V04")
    write_csv(OUT/"conditions.csv",jobs)
    with ProcessPoolExecutor(max_workers=8) as pool:
        occupancy=[r for batch in pool.map(build,product(MODES,PARTS)) for r in batch]
        write_csv(OUT/"occupancy.csv",occupancy)
        rows=list(pool.map(run,jobs))
        write_csv(OUT/"summary.csv",rows)
        print("Verified",sum(pool.map(validate,rows)),flush=True)
