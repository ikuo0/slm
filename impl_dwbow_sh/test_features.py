import unittest

import numpy as np
from features import make_basis, recent
from run import repetitions


class SignatureTests(unittest.TestCase):
    def test_s4(self):
        rank = np.arange(2, 24576)
        b, c = make_basis("S4", rank, np.arange(24576), 0, 1)
        self.assertEqual(b.shape, (24576, 4000))
        self.assertEqual(b[252:, :252].nnz, 0)
        self.assertEqual(c[252], c[4000])
        self.assertEqual(b[252, 3999], 0.2)
        self.assertEqual(b[3999, 252], -0.2)
        self.assertEqual(len({tuple(b[i].data) for i in range(252, 24576, 3748)}), 7)
        w = np.array([[0] * 30 + [252, 4000]])
        row = recent(w, b).toarray()[0]
        self.assertAlmostEqual(row[252], 1.5)
        self.assertAlmostEqual(row[0], sum(1 / d for d in range(3, 33)), places=6)
        self.assertEqual(repetitions("あいあいあい、、、、"), (True, 4))

    def test_past_boundary(self):
        from run import past_blocks

        ids = [0] * 32 + [2, 3] * 18 + [1]
        block = next(past_blocks([ids], np.array([1, 1, 1, 2]), np.arange(4)))
        self.assertEqual(block[:33].nnz, 0)
        self.assertEqual(block[33, 2], 1)
        np.testing.assert_allclose(
            block[34, 2:4].toarray()[0], np.array([1, 2]) / np.sqrt(5)
        )
