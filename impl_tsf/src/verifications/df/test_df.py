import unittest
import numpy as np
from scipy import sparse
from prepare import clean, eligible, split_positions, soft_weights
from engine import segment, counts, aggregate, search, metrics, features


class TestDF(unittest.TestCase):
    def test_clean(self):
        for title in ("■ 関連リンク","【関連記事】"):
            body, meta = clean(f"表題\n本文で関連記事を読む\nhttps://example.com\n[PR]\n{title}\n他")
            self.assertEqual(body,"表題\n本文で関連記事を読む")
            self.assertEqual(meta["urls"],1)
        self.assertFalse(eligible(range(6),range(3)))

    def test_splits(self):
        x = np.arange(5)
        cuts, pos = split_positions(5,np.random.default_rng(42))
        self.assertEqual(cuts,(1,2,3))
        self.assertEqual(len(np.unique(pos)),2)
        for a,b in (("quarter","last75"),("half","tail"),("first75","last25")):
            np.testing.assert_equal(np.r_[segment(x,cuts,pos,a),segment(x,cuts,pos,b)],x)

    def test_features(self):
        seq = [np.array([0,1,0])]
        p = np.array([[1.,2.],[3.,4.]])
        model = {"pce":p,"idf":np.array([2.,3.])}
        for m, expected in zip(("DF01","DF02","DF03"),([2,1],[4,3],[4/3,0.5])):
            np.testing.assert_allclose(features(seq,m,model).toarray(),[expected])
        b = counts(seq,2)
        w, delta = soft_weights(np.array([[.95,.85,.82,.65],[.85,.95,.82,.65]]),[True,True])
        self.assertAlmostEqual(delta,.1)
        np.testing.assert_allclose(w[0],[1,.1,10**-1.3,.001])
        for weights in (np.eye(2),w):
            h = aggregate(b,p,weights).reshape(-1,2)
            np.testing.assert_allclose(h.sum(0),2*p[0]*weights[0].sum()+p[1]*weights[1].sum())

    def test_search(self):
        x = np.tile([1.,0.],(15,1))
        x[14] = 0
        keys = list(range(15))
        ref = list(search(x.copy(),x.copy(),keys,15))
        self.assertEqual([r["rank"] for r in ref],list(range(1,15))+[16])
        self.assertAlmostEqual(metrics(ref)["mrr"],sum(1/i for i in range(1,15))/15)
        for y in (x,sparse.csr_matrix(x)):
            self.assertEqual(ref,list(search(y,y,keys,3)))
        self.assertEqual([j for j,_ in ref[12]["top"]],list(range(10)))

    def test_direct_ranking(self):
        rng = np.random.default_rng(41)
        q,d = rng.normal(size=(2,27,11))
        q[0] = 0
        d[3] = 0
        d[8] = d[9]
        for sparse_mode in (False, True):
            a,b = (sparse.csr_matrix(z) if sparse_mode else z.copy() for z in (q,d))
            actual = list(search(a,b,range(len(q)),block=5))
            for i,query in enumerate(q):
                if i in (0,3):
                    self.assertEqual(actual[i]["rank"],28)
                    self.assertEqual(actual[i]["rr"],0)
                    continue
                values = [round(float(query @ doc/(np.linalg.norm(query)*np.linalg.norm(doc))),10)
                          if doc.any() else -np.inf for doc in d]
                order = sorted(range(len(q)),key=lambda j:-values[j])
                self.assertEqual(actual[i]["rank"], order.index(i)+1)
                self.assertEqual([j for j,_ in actual[i]["top"]], order[:10])

    def test_cluster_table(self):
        rng = np.random.default_rng(0)
        p = rng.normal(size=(19,9))
        seq = [np.array([5,3,5,16,2])]
        model = {"pce":p}
        for k,hard,soft in ((8,"DF06","DF10"),(16,"DF07","DF11")):
            w = rng.random((len(p),k))
            w /= w.max(axis=1,keepdims=True)
            model[k] = {"hard":w.argmax(1),"soft":w}
            for method in (hard,soft):
                expected = np.zeros((k,9))
                for i in seq[0]:
                    if method==hard:
                        expected[w[i].argmax()] += p[i]
                    else:
                        expected += w[i,:,None]*p[i]
                np.testing.assert_allclose(features(seq,method,model).reshape(k,9),expected)
