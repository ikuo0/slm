import unittest
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from gen8.runner import dense_context, features
from gen9 import runner


class TestGen9(unittest.TestCase):
    def test_context_matches_gen8(self):
        lengths = tf.constant([*range(131), *range(3)])
        tokens = tf.constant([3, 4, 3, 5, 6] * 26 + [2, 5, 6, 2])
        positions = tf.constant([132, 32, 1, 33, 130, 0, 131, 128, 133, 34])
        xs = features(tokens, positions, tf.gather(lengths, positions), 9, 1, False)
        with patch.object(runner, 'V', 9):
            for past in (False, True):
                expected = dense_context(xs, 9, int(past))
                actual = runner.context.python_function(tokens, lengths, 1, positions, past)
                np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_projection_matches_exact_when_subspace_is_full(self):
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(41)
        x = rng.random((128, 8), dtype=np.float32)
        with tempfile.TemporaryDirectory() as root, patch.multiple(
            runner, V=8, K=3, RANK=8, ROOT=Path(root),
            corpus=lambda _: (x,), blocks=lambda *_: [tf.constant(x)]
        ):
            runner.bases(False)
            for method in ('PCA', 'SVD'):
                with np.load(Path(root) / f'{method}-recent.npz') as result:
                    mean = x.mean(0) if method == 'PCA' else np.zeros(8)
                    np.testing.assert_allclose(result['mean'], mean, atol=1e-6)
                    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
                    w = result['w']
                    np.testing.assert_allclose(w @ w.T, vt[:3].T @ vt[:3], atol=2e-4)

    def test_cache_labels_and_ratios(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root, patch.multiple(
            runner, V=9, ROOT=Path(root), context=runner.context.python_function
        ):
            lengths = np.arange(103, dtype=np.int32)
            tokens = lengths % 5 + 3
            for split in ('train', 'valid'):
                np.savez(Path(root) / f'{split}.npz', tokens=tokens, lengths=lengths, bos=1)
            for name in ('recent', 'past'):
                np.savez(Path(root) / f'PCA-{name}.npz', w=np.eye(9, 2048, dtype='f'),
                         mean=np.zeros(9, dtype='f'))
            runner.cache('PCA')
            ds = runner.cached_dataset(Path(root) / 'PCA/valid', 128, True, False)
            xs, labels = next(iter(ds))
            np.testing.assert_array_equal(labels, tokens)
            self.assertEqual(xs.shape, (103, 4102))
            np.testing.assert_allclose(xs[:, -6], lengths / 512)
            self.assertAlmostEqual(float(xs[0, 1]), sum(1/i for i in range(1, 33)), places=2)
            self.assertAlmostEqual(float(xs[33, 2048+3]), .5*np.log(2), places=3)
