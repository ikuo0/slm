import unittest
import numpy as np
from ntp import tsf, encode, hash_dwbow, WIDTHS


class Recent32(unittest.TestCase):
    def setUp(self):
        self.ids = np.r_[np.arange(3, 41), 3, 2051, 3, tsf.EOS]
        self.table = tsf.basis(self.ids, 1)

    def test_matches_folding_dwbow(self):
        from features import examples

        hashed = hash_dwbow(self.ids)
        for i, example in enumerate(examples(self.ids, 4096, tsf.BOS)):
            recent = example[0]
            expected = recent.reshape(2, 2048).sum(0)
            np.testing.assert_allclose(hashed[i], expected, atol=1e-5, rtol=6e-4)

    def test_collision_and_repetition(self):
        h = hash_dwbow(self.ids)
        self.assertAlmostEqual(float(h[-1, 3]), 1 + 1 / 2 + 1 / 3, places=3)
        self.assertEqual(h[-1, tsf.BOS], 0)
        self.assertEqual(np.count_nonzero(h[0]), 1)
        self.assertAlmostEqual(
            float(h[0, tsf.BOS]), sum(1 / d for d in range(1, 33)), places=2
        )

    def test_composition(self):
        a = encode(self.ids)
        b = encode(self.ids, self.table)
        self.assertEqual(a.shape, (len(self.ids), WIDTHS["TVHS01"]))
        self.assertEqual(b.shape, (len(self.ids), WIDTHS["TVHS02"]))
        np.testing.assert_array_equal(a, b[:, 288:])
        np.testing.assert_array_equal(tsf.encode(self.ids, self.table), b[:, :288])

    def test_only_previous_32(self):
        b = encode(self.ids, self.table)
        for i in [0, 1, 31, 32, 33, len(b) - 1]:
            changed = np.r_[self.ids[max(0, i - 32) : i], 77, 78]
            np.testing.assert_array_equal(b[i], encode(changed, self.table)[-2])
