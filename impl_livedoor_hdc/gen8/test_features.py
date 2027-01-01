import unittest

import numpy as np
import tensorflow as tf

from libs.features.gen4 import SplitContext
from gen8.runner import build, features


class Gen8Test(unittest.TestCase):
    def test_matches_p5a_and_ratio6(self):
        config = dict(recent_length=32, weight="inverse", recent_feature="sum",
                      bos=1, eos=2, past_feature="sum", past_length="all",
                      past_floor=.02, past_scale=32, past_transform="log1p",
                      past_factor=.5, length_ratio6=True)
        tokens, positions, lengths, expected = [], [], [], []
        for doc in ([3, 4, 3, 6] * 40, [5, 7]):
            ctx = SplitContext(np.empty((8, 0)), None, config)
            for n, token in enumerate([*doc, 2]):
                positions.append(len(tokens))
                lengths.append(n)
                expected.append(ctx.row().copy())
                tokens.append(token)
                ctx.add(token)
        args = (tf.constant(tokens), tf.constant(positions), tf.constant(lengths), 8, 1)
        for ratio in (False, True):
            actual = np.concatenate(features(*args, ratio), axis=1)
            np.testing.assert_allclose(actual, np.array(expected)[:, :actual.shape[1]], atol=1e-6)

    def test_two_projections(self):
        for ratio in (False, True):
            model = build(8, ratio)
            self.assertEqual(model.layers[-4].input.shape[-1], 4096 + 6 * ratio)
            self.assertIsNot(model.get_layer("dwbow32").kernel, model.get_layer("dwbow_all").kernel)
