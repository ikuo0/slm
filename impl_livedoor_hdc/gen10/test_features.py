import unittest

import numpy as np
import tensorflow as tf

from gen10 import runner as g
from gen8.runner import features, dense_context


class Gen10Test(unittest.TestCase):
    def test_features(self):
        tokens = tf.constant([3, 3, 4, 5]*10 + [2, 7, 8, 2])
        lengths = tf.constant([*range(41), 0, 1, 2])
        pos = tf.constant([0, 1, 32, 33, 39, 40, 41, 42, 43])
        xs = features(tokens, pos, tf.gather(lengths, pos), g.V, 1, False)
        for past in (False, True):
            np.testing.assert_allclose(g.context(tokens, lengths, 1, pos, past),
                                       dense_context(xs, g.V, int(past)), atol=1e-6)

    def test_roundtrip(self):
        values = np.random.default_rng(42).normal(size=(3, 8192)).astype('float16')
        values[0, :] = 0
        values[1, :128] *= .0001
        meta = tf.constant([[0, 2], [32, 24575], [4097, 333]])
        for mode in ('FP16', 'INT8'):
            packed = g.pack(tf.constant(values), meta, mode).numpy()
            self.assertEqual(packed.shape, (3, g.record_bytes(mode)))
            inputs, labels = g.decode(tf.constant([r.tobytes() for r in packed]), mode)
            np.testing.assert_array_equal(labels, meta[:, 1])
            result = g.Restore(autocast=False)(inputs).numpy()
            self.assertEqual(result.shape, (3, 8198))
            np.testing.assert_allclose(result[:, -6:], np.minimum(
                meta[:, :1].numpy()*g.RATIO6_SCALE, .25))
            decoded = result[:, :8192]
            if mode == 'FP16':
                np.testing.assert_array_equal(decoded, values)
            else:
                self.assertEqual(inputs['features'].dtype, tf.int8)
                bound = np.max(abs(values.astype('f').reshape(-1, 128)), 1)/254
                err = abs(decoded.astype('f') - values).reshape(-1, 128)
                self.assertTrue(np.all(err.max(1) <= 1.13*bound+6e-8))
                np.testing.assert_array_equal(decoded[0], 0)

    def test_idf_before_log_and_only_past(self):
        tokens = tf.constant([3, 3, 4] + [5]*34)
        lengths = tf.range(37)
        idf = tf.tensor_scatter_nd_update(tf.ones(g.V), [[3], [4]], [2., 4.])
        args = (tokens, lengths, 1, tf.constant([32, 33, 35]))
        np.testing.assert_array_equal(g.context(*args, False), g.context(*args, False, idf))
        past = g.context(*args, True, idf).numpy()
        self.assertFalse(past[0].any())
        self.assertAlmostEqual(float(past[1, 3]), .5*np.log1p(2.), places=6)
        weight = lambda x: .02 + .98/(1+x/32)**2
        self.assertAlmostEqual(float(past[2, 3]), .5*np.log1p(2*(weight(1)+weight(2))), places=6)
        self.assertAlmostEqual(float(past[2, 4]), .5*np.log1p(4.), places=6)

    def test_residual_components(self):
        values = tf.constant([1., 2., 4., 8., 16.])
        vectors = tf.eye(5)
        x = tf.constant([[1., 2., 3., 4., 5.]])
        ordinary, _, _ = g.select_components(values, vectors, 3, 0)
        np.testing.assert_array_equal(x @ ordinary, [[5., 4., 3.]])
        w, retained, excluded = g.select_components(values, vectors, 3, 2)
        np.testing.assert_array_equal(x @ w, [[3., 2., 1.]])
        top = ordinary[:, :2]
        np.testing.assert_allclose(x @ w, (x - (x @ top) @ tf.transpose(top)) @ w)
        self.assertEqual(float(retained), 7.)
        self.assertEqual(float(excluded), 24.)
