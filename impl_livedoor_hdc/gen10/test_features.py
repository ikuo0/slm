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
