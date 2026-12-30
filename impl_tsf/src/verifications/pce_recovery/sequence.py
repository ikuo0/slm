"""Document-disjoint TSF32 probe; only the tokenizer is shared with the full corpus."""
import json
import sys
from pathlib import Path
import numpy as np
from data import BASE, OUT, SEED

# Use the same SD and Fibonacci initialization as the original A05 experiment.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pce"))
from tbe import sd, sphere
sys.path.pop(0)

WINDOW=32
TRAIN_LIMIT=65536
TEST_LIMIT=16384
TASKS={"S01":-1,"S02":-2,"S08":-8,"NEXT":0,"LAST":-1}


def doc_split(ids,offsets):
    # Keep exact token-sequence duplicates together.
    groups={}
    for i,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        groups.setdefault(ids[lo:hi].tobytes(),[]).append(i)
    order=np.random.default_rng(SEED).permutation(len(groups))
    docs=list(groups.values())
    n=max(1,round(.2*len(groups)))
    return tuple(sorted(i for g in part for i in docs[g]) for part in (order[n:],order[:n]))


def positions(offsets,docs,limit):
    candidates=np.concatenate([np.arange(offsets[i]+WINDOW,offsets[i+1],dtype=np.int32)
                               for i in docs])
    choice=np.random.default_rng(SEED).choice(candidates,min(limit,len(candidates)),replace=False)
    return np.sort(choice)


def make_data(name):
    src=BASE/"alpha_sd"/name
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    ids=np.load(src/"ids.npy")
    offsets=np.load(src/"offsets.npy")
    vocab=len(np.load(src/"A05.table.npy"))
    train_docs,test_docs=doc_split(ids,offsets)
    training=[ids[offsets[i]:offsets[i+1]] for i in train_docs]
    flat=np.concatenate(training)
    radius=(np.bincount(flat,minlength=vocab)+1.)**(1/3)
    tbe=sphere(vocab)*(radius/radius.max())[:,None]
    pce=sd(flat,np.cumsum([0]+list(map(len,training))),tbe).astype(np.float32)
    train_pos=positions(offsets,train_docs,TRAIN_LIMIT)
    test_pos=positions(offsets,test_docs,TEST_LIMIT)
    np.savez(folder/"split.npz",train_docs=train_docs,test_docs=test_docs,
             train_pos=train_pos,test_pos=test_pos,table=pce)
    return ids,pce,train_pos,test_pos


def history(ids,pos,pce):
    return pce[ids[pos[:,None]+np.arange(-WINDOW,0)]].reshape(len(pos),-1)


def sequence(name,train):
    folder=OUT/name
    ids,pce,a,b=make_data(name)
    x,z=history(ids,a,pce),history(ids,b,pce)
    details=[]
    for code,delta in TASKS.items():
        xx,zz=(x[:,-9:],z[:,-9:]) if code=="LAST" else (x,z)
        y,t=ids[a+delta],ids[b+delta]
        count=np.bincount(y,minlength=len(pce))
        groups={"all":np.arange(len(t)), "seen":np.flatnonzero(count[t]>0),
                "unseen":np.flatnonzero(count[t]==0),"known":np.flatnonzero(t!=0)}
        for lo,hi in [(1,5),(5,20),(20,100),(100,np.inf)]:
            groups[f"{lo}-{hi}"]=np.flatnonzero((count[t]>=lo)&(count[t]<hi))
        details.append(dict(code=code,train=len(a),test=len(b),train_classes=int((count>0).sum()),
                            test_classes=len(np.unique(t)),seen_rate=float(np.mean(count[t]>0)),
                            majority_id=int(count.argmax()),baseline=float(np.mean(t==count.argmax()))))
        (folder/"baselines.json").write_text(json.dumps(details,indent=2))
        train(folder,code,len(pce),xx,y,[1,5,10],
              {"train":(xx,y,{"all":np.arange(len(y))}),"test":(zz,t,groups)})
