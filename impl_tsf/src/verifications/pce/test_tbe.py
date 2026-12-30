import tempfile
import unittest
from pathlib import Path

import numpy as np
from features import tables, basis
from tbe import boxes, sphere, repel, sd


class TestInitializers(unittest.TestCase):
    def test_sd_reference(self):
        ids = np.array([0, 1, 3, 2, 1, 1, 3])
        offsets = [0, 3, 7]
        b = basis(8)
        expected = dict(tables(ids, offsets, b))["TBE3-PCE(2,2)-SD"]
        np.testing.assert_allclose(sd(ids, offsets, b), expected)

    def test_volume(self):
        x = boxes(np.array([1., 3.]))
        np.testing.assert_allclose(np.abs(x[:,0]), [.75,.25])

    def test_repulsion_preserves_ids(self):
        ids = np.array([2,0,1,1,0,3,1],dtype=np.int32)
        before = ids.copy()
        with tempfile.TemporaryDirectory() as directory:
            x = repel(sphere(4), ids, np.array([0,4,7]), Path(directory))
        np.testing.assert_array_equal(ids,before)
        np.testing.assert_allclose(np.linalg.norm(x,axis=1), 1)
