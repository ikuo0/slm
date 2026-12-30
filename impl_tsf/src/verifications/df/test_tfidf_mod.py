import unittest
import numpy as np
from run_tfidf_mod import mapping, encode


class FoldTests(unittest.TestCase):
    def test_all_ids(self):
        cols = mapping(24576)
        np.testing.assert_array_equal(cols, np.arange(24576) % 2052)
        self.assertEqual(np.bincount(cols).max(), 12)
        self.assertEqual(np.bincount(cols).min(), 11)

    def test_collisions(self):
        cols = mapping(24576)
        idf = np.ones(len(cols))
        idf[2053] = 3
        seq = [np.array([1, 1, 2053, 13]), np.array([2053])]
        x = encode(seq, cols, idf)
        np.testing.assert_array_equal(x[:, 1], [5, 3])
        np.testing.assert_array_equal(x[:, 13], [1, 0])
        np.testing.assert_array_equal(x.sum(axis=1), [6, 3])
