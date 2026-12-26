"""疎行列のバッチ展開と FP32 チェックポイントの変換を検証する。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from tensorflow import keras
import tensorflow as tf

from libs.model import _expand_batch, _mixed_model, _sparse_dataset


class GPUTrainingTest(unittest.TestCase):
    def test_migration_and_reload(self):
        model = keras.Sequential(
            [
                keras.Input((4,)),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.LayerNormalization(),
                keras.layers.Dense(3, activation="softmax"),
            ]
        )
        model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        x = np.eye(4, dtype=np.float32)
        y = np.array([0, 1, 2, 0], dtype=np.int32)
        model.train_on_batch(x, y)
        mixed = _mixed_model(model)
        self.assertEqual(mixed.layers[0].compute_dtype, "float16")
        self.assertEqual(mixed(x).dtype, tf.float32)
        np.testing.assert_allclose(mixed(x), model(x), atol=0.003)
        for old, new in zip(
            model.optimizer.variables,
            mixed.optimizer.inner_optimizer.variables,
            strict=True,
        ):
            np.testing.assert_array_equal(old.numpy(), new.numpy())
        mixed.train_on_batch(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.keras"
            mixed.save(path)
            restored = keras.models.load_model(path)
            self.assertIs(_mixed_model(restored), restored)
            for old, new in zip(
                mixed.optimizer.variables, restored.optimizer.variables, strict=True
            ):
                np.testing.assert_array_equal(old.numpy(), new.numpy())
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 2)

    @unittest.skipUnless(tf.config.list_physical_devices("GPU"), "GPU が必要")
    def test_sparse_gpu_batches(self):
        x = sparse.csr_matrix([[0, 0], [0.3, 0], [1, -1]], dtype=np.float32)
        y = np.arange(3, dtype=np.int32)
        order = [2, 0, 1]
        seen = []
        for indices, values, labels in _sparse_dataset(x, y, order, 2):
            self.assertIn("GPU:0", values.device)
            with tf.device("/GPU:0"):
                dense = _expand_batch(indices, values, labels, 2)
            self.assertIn("GPU:0", dense.device)
            seen.extend(labels.numpy())
            np.testing.assert_array_equal(
                dense.numpy(), x[labels.numpy()].toarray().astype(np.float16)
            )
        self.assertEqual(seen, order)
