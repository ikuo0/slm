import tempfile
import unittest
from pathlib import Path

import numpy as np

from features import examples, read, write_split


class FeaturesTest(unittest.TestCase):
    def test_full_prefix(self):
        ids = [3, 4, 5] * 40 + [2]
        for i, (recent, history, y) in enumerate(examples(ids, 6, 1)):
            a, b = np.zeros(6), np.zeros(6)
            for d, token in enumerate(reversed([1] * 32 + ids[:i]), 1):
                if d <= 32:
                    a[token] += 1 / d
                elif d <= i:
                    b[token] += 0.02 + 0.98 / (1 + (d - 33) / 32) ** 2
            np.testing.assert_allclose(recent, a)
            np.testing.assert_allclose(history, b)
            self.assertEqual(y, ids[i])

    def test_reset_and_eos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            write_split(root, {"a": [3] * 33 + [2], "b": [4, 2]}, 5, 1, "float32")
            self.assertEqual(read(root / "offsets.json")["b"], [34, 36])
            np.testing.assert_array_equal(np.load(root / "targets.npy")[-3:], [2, 4, 2])
            old = np.load(root / "history.npy")
            self.assertEqual(old[33, 3], 1)
            self.assertFalse(old[32].any())
            self.assertFalse(old[34:].any())
            self.assertEqual(np.load(root / "recent.npy")[34, 3], 0)
