"""Check if token IDs are recoverable independently of MLP optimization."""
import csv
from collections import Counter, defaultdict
import numpy as np
from scipy.spatial import cKDTree
from data import OUT, BASE, CORPORA
from sequence import history, TASKS, WINDOW


def references(name):
    src=BASE/"alpha_sd"/name
    folder=OUT/name
    ids=np.load(src/"ids.npy")
    offsets=np.load(src/"offsets.npy")
    split=np.load(folder/"split.npz")
    a,b,table=split["train_pos"],split["test_pos"],split["table"]
    train_docs,test_docs=split["train_docs"],split["test_docs"]
    assert not set(train_docs).intersection(test_docs)
    assert len(set(train_docs)|set(test_docs))==len(offsets)-1
    for pos,docs in ((a,train_docs),(b,test_docs)):
        doc=np.searchsorted(offsets,pos,side="right")-1
        assert np.isin(doc,docs).all() and (pos-offsets[doc]>=WINDOW).all()
        assert len(np.unique(pos))==len(pos)
    # Reconstruction only needs the feature block at the requested position.
    tree=cKDTree(table)
    distance,index=tree.query(table)
    assert np.array_equal(index,np.arange(len(table))) and not np.any(distance)
    heldout=history(ids,b,table).reshape(len(b),WINDOW,-1)
    for code,delta in TASKS.items():
        if code.startswith("S"):
            predicted=tree.query(heldout[:,delta])[1]
            np.testing.assert_array_equal(predicted,ids[b+delta])
    # Compare NEXT with an empirical bigram using exactly the same training labels.
    counts=defaultdict(Counter)
    for x,y in zip(ids[a-1],ids[a]):
        counts[int(x)][int(y)]+=1
    majority=int(np.bincount(ids[a]).argmax())
    best={k:min(c,key=lambda token:(-c[token],token)) for k,c in counts.items()}
    guesses=np.array([best.get(int(x),majority) for x in ids[b-1]])
    train_windows={ids[i-WINDOW:i].tobytes() for i in a}
    shared=np.array([ids[i-WINDOW:i].tobytes() in train_windows for i in b])
    return dict(corpus=name,train_docs=len(train_docs),test_docs=len(test_docs),
                train_windows=len(a),test_windows=len(b),shared_windows=int(shared.sum()),
                exact_vocab=len(index),exact_acc=1.,bigram=float(np.mean(guesses==ids[b])),
                unk_rate=float(np.mean(ids[b]==0)))


if __name__=="__main__":
    rows=[references(name) for name in CORPORA]
    print(rows)
    with (OUT/"reference.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
