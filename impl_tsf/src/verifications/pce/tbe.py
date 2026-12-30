"""TBE initialization sweep with fixed PCE(2,2)-SD."""
import shutil
from run import run, write
from corpus import OUT, VOCAB
from features import basis
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

DEST = OUT / "tbe_sd"


def boxes(weights):
    """Bisect the longest side, giving each child its exact volume share."""
    order = np.random.default_rng(42).permutation(len(weights))
    cumulative = np.r_[0., weights[order].cumsum()]
    points = np.empty((len(order), 3))

    def split(lo, hi, corner, size):
        if hi-lo == 1:
            points[order[lo]] = corner + size/2
            return
        mid = (hi+lo)//2
        axis = size.argmax()
        step = np.zeros(3)
        fraction = (cumulative[mid]-cumulative[lo])/(cumulative[hi]-cumulative[lo])
        step[axis] = size[axis]*fraction
        half = size.copy()
        half[axis] = step[axis]
        split(lo, mid, corner, half)
        split(mid, hi, corner+step, size-step)

    split(0, len(order), -np.ones(3), np.full(3, 2.))
    return points


def sphere(n):
    i = np.arange(n)
    z = 1 - (2*i+1)/n
    r = np.sqrt(1-z*z)
    angle = np.pi*(3-np.sqrt(5))*i
    x = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
    return np.random.default_rng(42).permutation(x)


def repel(x, ids, offsets, folder):
    n = len(x)
    docs = sparse.csr_matrix((np.ones(len(ids), np.int32), ids.copy(), offsets.copy()),
                             shape=(len(offsets)-1,n))
    docs.sum_duplicates()
    docs.data.fill(1)
    matrix = docs.T.tocsr()
    edges = []
    for lo in range(0,n,256):
        counts = (matrix[lo:lo+256] @ docs).toarray()
        for i, row in enumerate(counts,lo):
            row[i] = 0
            candidates = np.flatnonzero(row)
            js = candidates[np.argsort(-row[candidates],kind="stable")[:32]]
            edges.extend((i,j,row[j]) for j in js)
    i,j,w = np.asarray(edges).T
    graph = sparse.csr_matrix((w,(i,j)),shape=(n,n))
    a,b,w = sparse.find(sparse.triu(graph.maximum(graph.T),1))
    weights = np.log1p(w.astype(float))
    history = []
    for iteration in range(21):
        diff = x[a]-x[b]
        den = (diff*diff).sum(axis=1)+0.001
        energy = (weights/den).sum()
        if history and energy >= history[-1]["energy"]:
            break
        best = x
        history.append(dict(step=iteration, pairs=len(a),energy=energy))
        force = diff*(weights/den**2)[:,None]
        g = np.zeros_like(x)
        np.add.at(g,a,force)
        np.add.at(g,b,-force)
        g -= x*(g*x).sum(axis=1,keepdims=True)
        x = x + (0.02/(1+iteration/5))*g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-12)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
    write(folder/"repulsion.csv",history)
    return best


def variants(n, freq, ids, offsets, folder):
    base = basis(n)
    for i,p in enumerate((1.,0.5,2.,3.),1):
        yield f"T{i:02}", np.sign(base)*np.abs(base)**p
    unit = sphere(n)
    yield "T05", unit
    for i,alpha in enumerate((0.5,-0.5),6):
        yield f"T{i:02}", boxes((freq+1.)**alpha)
    for i,alpha in enumerate((0.5,-0.5),8):
        radius = (freq+1.)**(alpha/3)
        yield f"T{i:02}", unit*(radius/radius.max())[:,None]
    yield "T10", repel(unit,ids,offsets,folder)


def sd(ids, offsets, base):
    total = np.zeros((len(base),6))
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        target = ids[lo:hi]
        x = np.pad(base[target], ((2,2),(0,0)))
        l = (x[:-4]+2*x[1:-3])/3
        r = (2*x[3:-1]+x[4:])/3
        np.add.at(total,target,np.column_stack(((l+r)/2,(r-l)/2)))
    count = np.bincount(ids,minlength=len(base)).clip(1)
    return np.column_stack((base,total/count[:,None]))


def experiment(name, destination=DEST, initializers=variants):
    src, folder = OUT/name, destination/name
    folder.mkdir(parents=True,exist_ok=True)
    for file in ("documents.json","tokenizer.model","offsets.npy","ids.npy"):
        shutil.copyfile(src/file,folder/file)

    def factory(ids, offsets, n):
        stats = []
        ids.flags.writeable = False
        freq = np.bincount(ids,minlength=n)
        np.save(folder/"frequency.npy",freq)
        order = np.argsort(-freq,kind="stable")
        for method, base in initializers(n,freq,ids,offsets,folder):
            table = sd(ids,offsets,base).astype(np.float32)
            if method == "T01":
                np.testing.assert_array_equal(table,np.load(src/"TBE3-PCE(2,2)-SD.table.npy"))
            norms = np.linalg.norm(table.reshape(n,3,3),axis=2)
            nearest = cKDTree(table[:,:3]).query(table[:,:3],k=2)[0][:,1]
            for label, rows in zip(("all","0-1%","1-10%","10-50%","50-100%"),
                                   [order,*np.split(order,[n//100,n//10,n//2])]):
                direct, add, sub = norms[rows].mean(axis=0)
                stats.append(dict(method=method,band=label,tokens=len(rows),direct=direct,
                                  sum_norm=add,diff_norm=sub,nearest=nearest[rows].mean(),
                                  min_dist=nearest[rows].min()))
            yield method, table
        write(folder/"norms.csv",stats)
    run(name,folder,factory)


if __name__ == "__main__":
    for name in VOCAB:
        experiment(name)
