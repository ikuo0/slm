"""One random incremental update per article and alignment across halves."""
from common import (DF,MODELS,ROOT,SLOTS,METHODS,MODES,SEED,load,np,sections,write_csv)
from layouts import select


def analyze(mode):
    docs=sections(load(DF/f"splits/{mode}.npz"),"full")
    rng=np.random.default_rng(SEED)
    cuts=[int(rng.integers(1,len(x))) for x in docs]
    groups=np.vstack([np.load(MODELS/"hash.npy")]+[
        load(MODELS/f"k{k}.npz")["hard"] for k in (128,64,32,16,8)])
    idf=np.load(DF/"models/idf.npy")
    race=np.load(MODELS/"race.npy")
    before,after=[select([x[:p+step] for x,p in zip(docs,cuts)],idf,groups,race)
                  for step in (0,1)]
    np.save(ROOT/f"{mode}_cuts.npy",cuts)
    left,right=[np.load(SLOTS/f"{mode}-{part}.npy") for part in ("half","tail")]
    for i,code in enumerate(METHODS):
        changed=(before[i]!=after[i]).sum(1)
        same=((left[i]==right[i]) & (left[i]>=0)).sum(1)
        common=[]
        aligned=[]
        for a,b in zip(left[i],right[i]):
            sa,sb=set(a.tolist())-{-1},set(b.tolist())-{-1}
            common.append(len(sa&sb))
            aligned.append(len(set(a[(a==b)&(a>=0)].tolist())))
        yield dict(mode=mode,method=code,change_rate=np.mean(changed>0),
                   changed_mean=changed.mean(),changed_p95=np.quantile(changed,.95),
                   changed_max=changed.max(),same_slots=same.mean(),
                   common_ids=np.mean(common),aligned_ids=np.mean(aligned),
                   alignment=sum(aligned)/sum(common))


if __name__=="__main__":
    write_csv(ROOT/"stability.csv",[r for mode in MODES for r in analyze(mode)])
