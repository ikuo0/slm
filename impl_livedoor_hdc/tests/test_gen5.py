import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from libs.features import run
from libs.features.gen4 import load_matrix
from libs.model import _inference


class Gen5Test(unittest.TestCase):
    @patch("tensorflow.keras.models.load_model")
    def test_prefix_and_inference(self, load):
        codec = Mock()
        codec.bos_id.return_value = 1
        for width, shards in [(1000, 1), (2000, 3), (4000, 3)]:
            with self.subTest(width=width), tempfile.TemporaryDirectory() as tmp:
                src, x, y, basis = [
                    Path(tmp) / f
                    for f in ("tokens.json", "x.npz", "y.npy", "basis.npz")
                ]
                prefix = [1] * 32
                ids = [3, 3, 3 + width, 4] + [5] * 32
                docs = {"a": prefix + ids + [2], "b": prefix + [4, 2]}
                src.write_text(
                    json.dumps(dict(vocab=4200, bos=1, eos=2, documents=docs))
                )
                run(
                    src,
                    x,
                    y,
                    basis,
                    recent_feature="sum",
                    past_feature=f"tfidf{width}",
                    past_normalize="l2",
                    feature_shards=shards,
                    weight="inverse",
                )
                with np.load(basis) as archive:
                    rare = 1 + np.log(3 / 2)
                    np.testing.assert_allclose(
                        archive["idf"][[3, 4, 3 + width]], [rare, 1, rare]
                    )
                matrix = load_matrix(x)[np.array([32, 33, 36, 37])].toarray()
                self.assertEqual(matrix.shape, (4, 4200 + width))
                past = matrix[:, 4200:]
                self.assertFalse(past[[0, 3]].any())
                self.assertEqual(past[1, 3], 1)
                expected = np.zeros(width)
                expected[3:5] = [3 * rare, 1]
                np.testing.assert_allclose(past[2], expected / np.linalg.norm(expected))
                self.assertAlmostEqual(
                    matrix[2, 5], sum(1 / i for i in range(1, 33)), places=5
                )
                make, _ = _inference(Path("mock"), basis, codec, prefix + ids)
                np.testing.assert_array_equal(make().row(), matrix[2])
