import unittest
import numpy as np
from run_tfidf2048 import encode, select, WIDTH


class FixedVocabularyTests(unittest.TestCase):
    def test_columns(self):
        ids = np.array([20, 30, 40])
        idf = np.arange(50, dtype=float)
        seq = [np.array([30, 20, 30, 9]), np.array([40, 20])]
        np.testing.assert_array_equal(encode(seq, ids, idf), [[20, 60, 0], [20, 0, 40]])

    def test_total_score_and_ties(self):
        ids = np.r_[np.arange(WIDTH + 1), WIDTH]
        idf = np.ones(WIDTH + 1)
        idf[1] = 3
        order, _, _ = select(ids, idf)
        np.testing.assert_array_equal(order[:4], [1, WIDTH, 0, 2])
        self.assertNotIn(WIDTH - 1, order)
