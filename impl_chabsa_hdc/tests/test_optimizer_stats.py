"""記録あり・なしで Adam の更新が等しいことを確認する。"""
import unittest

import numpy as np
from tensorflow import keras
from libs.model import optimizer_stats


class OptimizerStatsTest(unittest.TestCase):
    def test_adam_step(self):
        net = keras.Sequential([
            keras.Input((3,)),
            keras.layers.Dense(3, activation="softmax", name="output"),
        ])
        ref = keras.models.clone_model(net)
        ref.set_weights(net.get_weights())
        for model in (net, ref):
            model.compile(keras.optimizers.Adam(0.0005, beta_1=0.0, beta_2=0.99),
                          "sparse_categorical_crossentropy", metrics=["accuracy"])
        step, fields = optimizer_stats.instrument(net)
        data = (np.eye(3, dtype=np.float32), np.array([1, 1, 2], dtype=np.int32))
        for i in range(2):
            before = net.get_weights()
            _, stats = step(data)
            info = dict(zip(fields, stats.numpy()))
            ref.train_step(data)
            self.assertEqual(info["updates"], i + 1)
            self.assertEqual(info["skipped"], 0)
            self.assertAlmostEqual(info["output_grad"], info["output_m"], places=5)
            delta = np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(before, net.get_weights())))
            self.assertAlmostEqual(info["output_delta"], delta, places=6)
            for a,b in zip(net.get_weights(), ref.get_weights()):
                np.testing.assert_allclose(a,b,atol=1e-6)
