import unittest

import numpy as np

from features import basis, context, tables
from search import scores, rank


class TestPCE(unittest.TestCase):
    def test_features(self):
        x = [np.array([[v]], dtype=float) for v in (1,2,8,3,4)]
        h = dict(context(x, 2))
        np.testing.assert_allclose(h["PWS"], [[3]])
        np.testing.assert_allclose(h["SD"], [[2.5,5/6]])
        np.testing.assert_allclose(h["AOP"], [[(2+16+24+12)/4]])
        y = [np.array([[i, i*i]]) for i in range(5)]
        forward = dict(context(y,4))["AOP"].reshape(2,2)
        reverse = dict(context(y[::-1],4))["AOP"].reshape(2,2)
        np.testing.assert_allclose(forward.T, reverse)
        self.assertFalse(np.array_equal(forward, reverse))

    def test_no_leakage_and_averaging(self):
        tbe = basis(8)
        t = dict(tables(np.array([1,2,2]), [0,2,3], tbe))
        self.assertEqual(len(t), 7)
        for v in t.values():
            np.testing.assert_equal(v[:,:3], tbe)
        np.testing.assert_allclose(t["TBE3-PCE(4,0)-PWS"][2,3:], tbe[1]*0.2)

    def test_search(self):
        x = np.random.default_rng(2).normal(size=(31,6))
        q = x[10:15]
        values = scores(x, q, [0,8,9,31], block=3)
        for i, value in enumerate(values):
            if i <= 3 or 9 <= i <= 26:
                y = x[i:i+5]
                expected = (q*y).sum()/np.linalg.norm(y)/np.linalg.norm(q)
                self.assertAlmostEqual(value, expected)
            else:
                self.assertEqual(value, -np.inf)
        with self.assertRaises(ValueError):
            scores(x, q*0, [0,31])

    def test_ties(self):
        ids = np.arange(30)
        ids[0:2] = ids[20:22]
        values = np.ones(30)
        values[-1] = -np.inf
        raw, review, stats = rank(values, ids, 20, 2)
        self.assertEqual(raw[0], 20)
        self.assertEqual(stats["same_ties"], 1)
        self.assertEqual(review, list(range(1,10)))
        values[20] = 0
        self.assertNotIn(20, rank(values, ids, 20, 2)[0])
