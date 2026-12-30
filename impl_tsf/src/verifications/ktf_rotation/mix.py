"""R09: filter to R08's top 128 IDs before applying the R02 selector."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from common import (ROOT,SLOTS,MODELS,DF,METHODS,MODES,PARTS,NORMS,SPLITS,WIDTH,
                    np,load,sections,write_csv,read)
from main import trial
from audit import check

OUT=ROOT/"mix"
SAVED=OUT/"slots"
CODES=("R09",)


def mixed(top, winners):
    # Any hash bucket containing a global top-128 ID has a top-128 winner.
    # Encode (article, ID) to prevent matching an ID from a different article.
    base=np.arange(len(top),dtype=np.int64)[:,None]*32768
    keep=np.isin(base+winners,base+top,kind="sort")
    return np.where(keep,winners,-1).astype(np.int16)


def prepare_part(job):
    mode,part=job
    source=np.load(SLOTS/f"{mode}-{part}.npy",mmap_mode="r")
    top=source[METHODS.index("R08")]
    winners=source[METHODS.index("R02")]
    result=mixed(top,winners)
    # Independent check: explicitly hash the retained IDs by their original TF-IDF.
    h=np.load(MODELS/"hash.npy")[0]
    idf=np.load(DF/"models/idf.npy")
    docs=sections(load(DF/f"splits/{mode}.npz"),part)
    direct=np.full_like(result,-1)
    for i,doc in enumerate(docs):
        ids,tf=np.unique(doc,return_counts=True)
        rank=ids[np.lexsort((ids,-tf*idf[ids]))[:WIDTH]]
        assert np.array_equal(np.sort(rank),top[i,:len(rank)])
        buckets,first=np.unique(h[rank],return_index=True)
        direct[i,buckets]=rank[first]
    np.testing.assert_array_equal(result,direct)
    np.save(SAVED/f"{mode}-{part}.npy",result[None])
    filled=(result>=0).sum(1)
    return dict(mode=mode,part=part,selected=(top>=0).sum(1).mean(),
                original=(winners>=0).sum(1).mean(),kept=filled.mean(),
                lost=((top>=0).sum(1)-filled).mean(),unchanged=np.all(result==winners,axis=1).mean())


def run(row):
    return trial(row,OUT,SAVED,CODES)


def verify(row):
    return check(row,OUT,SAVED,CODES)


if __name__=="__main__":
    SAVED.mkdir(parents=True,exist_ok=True)
    jobs=[dict(condition=f"{mode}-{v}-R09-{norm}",mode=mode,split=v,method="R09",norm=norm)
          for mode,v,norm in product(MODES,SPLITS,NORMS)]
    write_csv(OUT/"conditions.csv",jobs)
    with ProcessPoolExecutor(max_workers=8) as pool:
        stats=list(pool.map(prepare_part,product(MODES,PARTS)))
        write_csv(OUT/"occupancy.csv",stats)
        results=list(pool.map(run,sorted(jobs,key=lambda r:r["split"]!="V04")))
        write_csv(OUT/"summary.csv",results)
        print("Verified",sum(pool.map(verify,results)),flush=True)
