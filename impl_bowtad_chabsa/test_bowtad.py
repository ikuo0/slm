import unittest
import numpy as np
from bowtad import encode, spiral, windows


class TestAngular(unittest.TestCase):
    def test_anchor_padding(self):
        xy = np.array([[1,0],[1,1],[0,1]])
        bow, tad = encode(np.array([[0,1,2,-1]]), xy, 3)
        want = np.zeros((4,3,2))
        want[0,0] = want[0,1] = want[1,0] = [1,0]
        np.testing.assert_allclose(tad.reshape(want.shape), want/np.sqrt(3), atol=1e-7)
        np.testing.assert_allclose(bow[0], np.ones(3)/np.sqrt(3))

    def test_reverse_no_target(self):
        meta = dict(window=40, bos=1)
        rows = windows(np.arange(3, 53), meta)
        np.testing.assert_array_equal(rows[0,:32], 1)
        np.testing.assert_array_equal(rows[0,32:], -1)
        np.testing.assert_array_equal(rows[2,:4], [4,3,1,1])
        np.testing.assert_array_equal(rows[50], np.arange(52,12,-1))

    def test_repeats(self):
        xy = spiral(np.array([2,4,2]))
        np.testing.assert_allclose(xy[1], [1,0])
        bow, tad = encode(np.array([[1,1,1],[0,0,1]]), xy, 2)
        np.testing.assert_array_equal(tad[0], 0)
        np.testing.assert_allclose(bow[1], np.array([2,1,0])/np.sqrt(5))
