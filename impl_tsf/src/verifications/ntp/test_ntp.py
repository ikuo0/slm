import unittest
import numpy as np
from ntp import BOS, EOS, FUTURE, basis, encode


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.r_[np.arange(3, 53), EOS]
        self.table = basis(self.ids, 1)

    def test_no_future_information(self):
        original = encode(self.ids, self.table)
        for i in range(len(self.ids)):
            changed = self.ids.copy()
            changed[i:] = 100
            np.testing.assert_array_equal(encode(changed, self.table)[i], original[i])

    def test_history_limit(self):
        x = encode(self.ids, self.table)
        np.testing.assert_array_equal(x[-1], encode(self.ids[-33:], self.table)[-1])
        np.testing.assert_array_equal(x[0], encode([99], self.table)[0])

    def test_reference_formula(self):
        x = encode(self.ids, self.table).reshape(-1, 32, 9)
        for t in [0, 1, 2, 31, 32, 33, 50]:
            window = [BOS] * 2 + ([BOS] * 32 + self.ids[:t].tolist())[-32:] + [FUTURE] * 2
            for j in range(32):
                a, b, target, c, d = self.table[window[j : j + 5]]
                left = (a + 2 * b) / 3
                right = (2 * c + d) / 3
                expected = np.r_[target, (left + right) / 2, (right - left) / 2]
                np.testing.assert_array_equal(x[t, j], expected.astype(np.float16))

    def test_frequency(self):
        table = basis(np.array([3, 3, 3, EOS]), 1)
        radii = np.linalg.norm(table, axis=1)
        np.testing.assert_allclose(
            radii[[BOS, EOS, 3, FUTURE, 0]] ** 3, [0.5, 0.5, 1, 0.25, 0.25]
        )
