import unittest

import numpy as np
import tensorflow as tf

from libs.features.gen4 import SplitContext
from gen8.runner import BLOCK, blocked, build, features, gather_dense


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
            rows, cols, values, _ = features(*args, ratio)
            actual = tf.scatter_nd(tf.stack([rows, cols], 1), values,
                                   [len(tokens), 16 + 6 * ratio]).numpy()
            np.testing.assert_allclose(actual, np.array(expected)[:, :actual.shape[1]], atol=1e-6)

    def test_gather_matches_dense_and_gradient(self):
        # Cross a block boundary and include repeated row and column indices.
        n = BLOCK + 5
        rows, cols = tf.range(n) // 17, tf.range(n) % 13
        weights = tf.cast(tf.range(n) % 7, tf.float32) / 7
        size = (n + 16) // 17
        xs = blocked((rows, cols, weights, tf.zeros(size, tf.int32)))
        dense = tf.scatter_nd(tf.stack([rows, cols], 1), weights, [size, 13])
        kernel = tf.Variable(tf.random.stateless_normal([13, 8], [1, 2]))
        upstream = tf.random.stateless_normal([size, 8], [3, 4])
        with tf.GradientTape() as tape:
            actual = gather_dense(kernel, xs)
        grad = tape.gradient(actual, kernel, output_gradients=upstream)
        np.testing.assert_allclose(actual, dense @ kernel, atol=1e-5)
        np.testing.assert_allclose(grad, tf.transpose(dense) @ upstream, atol=1e-4)

    def test_direct_first_layer(self):
        for ratio in (False, True):
            model = build(8, ratio)
            layer = model.get_layer("gather_dense")
            width = 16 + 6 * ratio
            self.assertEqual(layer.kernel.shape, (width, 1024))
            self.assertEqual(model.count_params(), (width + 1) * 1024 + 1025 * (1024 + 8))
            xs = features(tf.constant([1]), tf.zeros(2, tf.int32),
                          tf.zeros(2, tf.int32), 8, 1, ratio)
            self.assertEqual(model(blocked(xs)).shape, (2, 8))

    def test_shared_cache_and_trials(self):
        import tempfile
        from pathlib import Path
        from gen8 import runner as g
        self.assertEqual([(ae, ratio) for _, ae, ratio in g.TRIALS_G8],
                         [(True, True), (True, False), (False, True), (False, False)])
        doc = [1] * 32 + [3, 4, 5] * 13 + [2]
        data = dict(documents={"a": doc}, vocab=8, bos=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g.pretrain(data, root, 16, 1, validation=data)
            pair = g.load_encoders(root, 8)
            self.assertTrue(all(not enc.trainable for enc in pair))
            g.cache_split(root / "valid", data, pair, 16, False)
            def read(ratio):
                return next(iter(g.cached_dataset(root / "valid", 64, ratio, False)))
            base, y = read(False)
            extra, y2 = read(True)
            self.assertEqual(base.shape, (40, 4096))
            self.assertEqual(extra.shape, (40, 4102))
            np.testing.assert_array_equal(y, doc[32:])
            np.testing.assert_array_equal(y, y2)
            np.testing.assert_array_equal(base, extra[:, :4096])
            np.testing.assert_allclose(extra[:, 4096], .25 * np.arange(40) / 128)
            for ratio in (True, False):
                model = g.build_cached(8, ratio)
                self.assertEqual(model(extra if ratio else base).shape, (40, 8))

    def test_position_cycle(self):
        from gen8.ae import positions
        for n in (100, 103):
            parts = [positions(n, i) for i in range(4)]
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(n))
            self.assertTrue(all(abs(len(p) - n / 4) < 1 for p in parts))
            self.assertFalse(np.array_equal(parts[0], positions(n, 4)))
            np.testing.assert_array_equal(positions(n, 0, True), positions(n, 8, True))

    def test_weighted_mse(self):
        from gen8.ae import weighted_mse
        np.testing.assert_allclose(weighted_mse(tf.constant([[0., 2.]]),
                                               tf.constant([[2., 1.]])), [7.])

    def test_resume_keeps_position_history(self):
        import csv
        import tempfile
        from pathlib import Path
        from gen8 import runner as g
        data = dict(documents={"first": [1]*32 + [4]*7 + [2],
                               "second": [1]*32 + [5]*31 + [2]}, vocab=8, bos=1)
        tokens, lengths = g.ae.arrays(data)
        self.assertEqual(len(tokens), 40)
        self.assertEqual(int(lengths[8]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for end in (1, 2, 2):
                g.pretrain(data, root, 16, end, only="recent", validation=data)
            with (root / "recent.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["epoch"] for r in rows], ["1", "2"])
            self.assertEqual([r["positions"] for r in rows], ["10", "10"])
            self.assertTrue((root / "recent.weights.h5").exists())
