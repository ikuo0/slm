import unittest
import numpy as np
from run_local import local, pool


class LocalTests(unittest.TestCase):
    def test_context(self):
        base = np.eye(3)
        ids = np.array([0, 1, 0, 2, 1])
        x = local(ids, base)
        l = (base[0] + 2 * base[1]) / 3
        r = (2 * base[2] + base[1]) / 3
        np.testing.assert_allclose(x[2], np.r_[base[0], (l + r) / 2, (r - l) / 2])
        self.assertFalse(np.allclose(x[0], x[2]))
        np.testing.assert_allclose(
            local(ids[2:3], base)[0], np.r_[base[0], np.zeros(6)]
        )
        half = local(ids[:3], base)
        np.testing.assert_allclose(half[-1, 3:], np.r_[l / 2, -l / 2])

    def test_memberships_and_idf(self):
        x = np.eye(9)[:2] * np.array([[2], [3]])
        hard, soft = pool(x, np.array([1.0, 4.0]), np.eye(9)[:2], 1.0)
        expected = np.column_stack((x, x * [[1.0], [4.0]]))
        np.testing.assert_allclose(hard, expected)
        np.testing.assert_allclose(soft, np.array([[1, 0.1], [0.1, 1]]) @ expected)

    def test_same_id_different_cluster(self):
        x = local(np.array([0, 1, 0]), np.eye(3))[[0, 2]]
        centers = x / np.linalg.norm(x, axis=1, keepdims=True)
        hard, _ = pool(x, np.ones(2), centers, 0.1)
        np.testing.assert_allclose(hard[:, :9], x)
