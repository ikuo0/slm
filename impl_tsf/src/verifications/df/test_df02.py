import unittest
import numpy as np

from run_02 import build, pairs
from engine import search


class TestExtension(unittest.TestCase):
    def test_plan(self):
        jobs=pairs()
        self.assertEqual(len(jobs),96)
        for a,b in jobs:
            self.assertEqual(int(b["dim"]),int(a["k"])*9+1)
            self.assertEqual(int(a["dim"]),int(a["k"])*9)
            self.assertEqual(int(b["method"][2:]),int(a["method"][2:])+1)

    def test_aggregate_with_idf(self):
        rng=np.random.default_rng(42)
        p=rng.normal(size=(6,9))
        idf=np.arange(1.,7)
        weights=rng.random((6,3))
        seq=[np.array([2,4,2,1]),np.array([1,5]),np.array([3,3,3])]
        keys=["a","b","c"]
        x,length=build(seq,p*idf[:,None],weights,keys)
        for i,q in enumerate(seq):
            expected=sum(np.outer(weights[j],p[j])*idf[j] for j in q).ravel()
            np.testing.assert_allclose(x[i],expected/np.linalg.norm(expected))
            self.assertAlmostEqual(length[i],np.log1p(len(q)))
        d=np.column_stack((x,length))
        for i,result in enumerate(search(d,d,keys)):
            for j,score in result["top"]:
                value=(x[i]@x[j]+length[i]*length[j])/np.sqrt((1+length[i]**2)*(1+length[j]**2))
                self.assertAlmostEqual(value,score,places=9)

    def test_zero(self):
        x,l=build([np.array([0,1])],np.array([[1.],[-1.]]),np.ones((2,1)),["a"])
        self.assertEqual(l[0],0)
        self.assertEqual(x[0,0],0)

    def test_soft_example_before_normalization(self):
        from engine import aggregate, counts
        p=np.arange(1.,10.)[None,:]
        result=aggregate(counts([np.array([0])],1),p,np.array([[1.,.1,.05]]))
        np.testing.assert_allclose(result.reshape(3,9)[1,:3],[.1,.2,.3])
