"""Compare optimized selection with a direct per-document implementation."""
import unittest
from collections import Counter
from common import np,WIDTH,METHODS,plan
from layouts import compile_selector,select
from main import vectors


def reference(doc,idf,groups,race):
    seen=Counter()
    single=[-1]*WIDTH
    dual=[-1]*WIDTH

    def priority(t):
        return (seen[t]*idf[t],-t) if t!=-1 else (-1,0)

    for t in doc:
        seen[t]+=1
        if t not in single:
            i=min(range(WIDTH),key=lambda i:priority(single[i]))
            if priority(t)>priority(single[i]):
                single[i]=t
        if t not in dual:
            i=min(groups[:2,t],key=lambda i:priority(dual[i]))
            if priority(t)>priority(dual[i]):
                dual[i]=t
    ordered=sorted(seen,key=priority,reverse=True)

    def group_slots(g,cap):
        result=[]
        for b in range(WIDTH//cap):
            keep=sorted([t for t in ordered if g[t]==b][:cap])
            result+=keep+[-1]*(cap-len(keep))
        return result

    out=[single]
    for i in range(5):
        out.append(group_slots(groups[0]%(WIDTH>>i),1<<i))
    out.append(dual)
    for i in range(5):
        out.append(group_slots(groups[2+i],1<<i))
    time=race[ordered]/np.array([seen[t]*idf[t] for t in ordered])[:,None]
    out.append(np.array(ordered)[time.argmin(0)])
    out.append(sorted(ordered[:WIDTH])+[-1]*max(0,WIDTH-len(ordered)))
    return np.stack(out)


class TestRotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compile_selector()

    def test_all(self):
        rng=np.random.default_rng(12)
        n=250
        groups=np.stack([rng.integers(k,size=n) for k in (128,128,128,64,32,16,8)])
        groups[1]=(groups[0]+1)%128
        ids=np.arange(n)
        docs=[ids[:1],ids,np.r_[ids,ids[::-1],ids[-1]],rng.integers(n,size=350)]
        race=rng.exponential(size=(n,128))
        for weights in (np.ones(n),rng.random(n)+1):
            got=select(docs,weights,groups,race)
            for i,x in enumerate(docs):
                expected=reference(x.tolist(),weights,groups,race)
                for j,m in enumerate(METHODS):
                    np.testing.assert_equal(got[j,i],expected[j],err_msg=m)

    def test_plan(self):
        self.assertEqual(len(set(r["condition"] for r in plan())),336)

    def test_zero_padding(self):
        table=np.vstack((np.ones((3,9)),np.zeros(9)))
        x=vectors(np.array([[0,-1,1]]),table)
        np.testing.assert_equal(x[0,9:18],np.zeros(9))
        self.assertEqual(x.sum(),18)

    def test_widths(self):
        from widths import select
        rng=np.random.default_rng(42)
        for w in (128,256,512):
            h=rng.integers(0,w,2048)
            for n in (36,w,2*w):
                order=rng.permutation(len(h))[:n]
                expected=np.full(w,-1)
                for t in order[:w]:
                    if expected[h[t]]==-1:
                        expected[h[t]]=t
                np.testing.assert_array_equal(select(order,h,w),expected)
