import unittest
import numpy as np
from perturb import SIZE, compact, measure, representations, windows, column_table


class PerturbTests(unittest.TestCase):
    def test_alignment(self):
        x = np.array([[0, -1, 2, -1, 4]])
        np.testing.assert_array_equal(compact(x, 2), [[-1, 0, 2, 4, -1]])
        np.testing.assert_array_equal(compact(x, 4), [[-1, -1, 0, 2, 4]])

    def test_boundaries(self):
        ids = np.arange(11)
        np.testing.assert_array_equal(windows(ids, [0, 5, 11], [5]), [0, 6])
        table = column_table(ids, [0, 5, 11], np.ones((11, 3)), 2)
        np.testing.assert_array_equal(table[5, :2], np.zeros((2, 3)))

    def test_mask(self):
        base = np.arange(15.0).reshape(5, 3)
        columns = column_table(np.arange(5), [0, 5], base, 2)
        x = np.array([[0, 1, 2, 3, -1], [0, 1, 2, 3, 4]])
        features = dict(representations(x, 2, columns, np.tile(base, (1, 3))))
        np.testing.assert_allclose(
            features["Mean4+T"][0, 3:], base[[0, 1, 3]].sum(0) / 4
        )
        self.assertFalse(features["PCE9-seq"][0, -9:].any())
        self.assertFalse(np.array_equal(*features["SD+T"]))
        np.testing.assert_array_equal(*features["PCE9-fixed"])

    def test_ties(self):
        x = np.ones((SIZE, 3))
        sim, credit, unique = measure(x, x)
        np.testing.assert_allclose(sim, 1)
        np.testing.assert_allclose(credit, 1 / SIZE)
        self.assertFalse(unique.any())
