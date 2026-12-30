"""Document features and exhaustive, blocked retrieval."""
import numpy as np
from scipy import sparse

METHODS = {"DF01":"BoW","DF02":"TF-IDF","DF03":"DWBoW","DF06":"Hard 8",
           "DF07":"Hard 16","DF10":"Soft 8","DF11":"Soft 16"}
SPLITS = {"V01":("full","full"),"V02":("half","full"),"V03":("random","full"),
          "V04":("half","tail"),"V05":("quarter","last75"),"V06":("first75","last25")}


def segment(x, cuts, positions, part):
    a,b,c = cuts
    if part=="random":
        return x[positions]
    return {"full":x,"quarter":x[:a],"last75":x[a:],"half":x[:b],
            "tail":x[b:],"first75":x[:c],"last25":x[c:]}[part]


def sections(corpus, part):
    ids, offsets = corpus["ids"], corpus["offsets"]
    positions, po = corpus["positions"], corpus["pos_offsets"]
    return [segment(ids[a:b],corpus["cuts"][i],positions[po[i]:po[i+1]],part)
            for i,(a,b) in enumerate(zip(offsets,offsets[1:]))]


def counts(seq, vocab, weighted=False):
    offsets = np.cumsum([0]+list(map(len,seq)))
    indices = np.concatenate(seq)
    if weighted:
        data = 1.0/(np.repeat(offsets[1:],np.diff(offsets))-np.arange(len(indices)))
    else:
        data = np.ones(len(indices))
    matrix = sparse.csr_matrix((data,indices,offsets),shape=(len(seq),vocab))
    matrix.sum_duplicates()
    return matrix


def aggregate(bow, pce, weights):
    # Each column of weights encodes one cluster's contribution per token ID.
    table = (weights[:,:,None]*pce[:,None,:]).reshape(len(pce),-1)
    return bow @ table


def features(seq, method, model):
    pce = model["pce"]
    bow = counts(seq,len(pce),method=="DF03")
    if method=="DF02":
        bow.data *= model["idf"][bow.indices]
    if method in ("DF01","DF02","DF03"):
        return bow
    k = int(METHODS[method].split()[-1])
    if method in ("DF06","DF07"):
        weights = np.eye(k)[model[k]["hard"]]
    else:
        weights = model[k]["soft"]
    return aggregate(bow,pce,weights)


def size(x):
    if sparse.issparse(x):
        return x.data.nbytes+x.indptr.nbytes+x.indices.nbytes
    return x.nbytes


def normalize(x, keys):
    if sparse.issparse(x):
        norms = np.sqrt(x.multiply(x).sum(1).A1)
    else:
        norms = np.linalg.norm(x,axis=1)
    if not np.isfinite(norms).all():
        raise ValueError(f"Nonfinite feature: {keys[np.flatnonzero(~np.isfinite(norms))[0]]}")
    invalid = norms==0
    norms[invalid] = 1
    if sparse.issparse(x):
        x.data /= np.repeat(norms,np.diff(x.indptr))
    else:
        x /= norms[:,None]
    return invalid


def search(q, d, keys, block=256):
    """Normalize the input arrays in place. Rows must follow ascending document ID."""
    n = len(keys)
    invalid_q = normalize(q, keys)
    invalid_d = invalid_q if q is d else normalize(d, keys)
    target = d.T.tocsr() if sparse.issparse(d) else d.T
    doc = np.arange(n)
    top = min(10,n)
    for lo in range(0,n,block):
        sims = q[lo:lo+block] @ target
        if sparse.issparse(sims):
            sims = sims.toarray()
        if not np.isfinite(sims).all():
            a,b = np.argwhere(~np.isfinite(sims))[0]
            raise ValueError(f"Nonfinite similarity: {keys[lo+a]}, {keys[b]}")
        sims.round(10,out=sims)
        sims[:,invalid_d] = -np.inf
        for i,row in enumerate(sims,lo):
            invalid = invalid_q[i] or invalid_d[i]
            correct = row[i]
            higher = np.count_nonzero(row>correct)
            tied = row==correct
            rank = n+1 if invalid else 1+higher+np.count_nonzero(tied[:i])
            threshold = np.partition(row,n-top)[n-top]
            above = doc[row>threshold]
            boundary = np.flatnonzero(row==threshold)[:top-len(above)]
            pool = np.concatenate((above,boundary))
            order = pool[np.lexsort((pool,-row[pool]))]
            yield dict(rank=rank,score=None if invalid else float(correct),
                       rr=0. if invalid else 1./rank,
                       ties=0 if invalid else np.count_nonzero(tied)-1,
                       higher=None if invalid else higher,
                       invalid_query=int(invalid_q[i]),invalid_target=int(invalid_d[i]),
                       top=[(int(j),None if invalid_d[j] or invalid_q[i] else float(row[j]))
                            for j in order])


def metrics(results):
    n = len(results)
    ranks = np.array([r["rank"] for r in results])
    return dict(mrr=float(np.mean([r["rr"] for r in results])),
                median_rank=float(np.median(ranks)),
                **{f"top{k}":float(np.mean(ranks<=min(k,n))) for k in (1,5,10)},
                invalid=int((ranks>n).sum()),tied=sum(r["ties"]>0 for r in results),
                tie_lost=sum(r["higher"]==0 and r["rank"]>1 for r in results))
