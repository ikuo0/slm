"""初期化方式の選択、新規学習と再開を検証する。"""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse
from tensorflow import keras
from libs import model


class InitializationTest(unittest.TestCase):
    def test_cli(self):
        parser = argparse.ArgumentParser()
        model.add_training_options(parser)
        self.assertIsNone(parser.parse_args([]).learn_options.initializer)
        for name in ("--training-options", "--learn-options"):
            options = parser.parse_args(
                [name, " Dropout=0.2, LsUv , layerNormalization "]
            ).learn_options
            self.assertEqual(options, model.LearnOptions(True, 0.2, "lsuv"))
        self.assertEqual(
            model.parse_learn_options("He_Normal"),
            model.LearnOptions(False, 0, "henormal"),
        )
        options = parser.parse_args(
            ["--training-options=LSUV,ELM,LayerNormalization"]
        ).learn_options
        self.assertEqual(options, model.LearnOptions(True, 0, "lsuv", True))
        for invalid in (
            "ELM,elm",
            "ELM=1",
            "LDI",
            "LSUV,Orthogonal",
            "HeNormal,he_normal",
            "lsuv=1",
            "none,LSUV",
        ):
            with self.assertRaises(argparse.ArgumentTypeError):
                model.parse_learn_options(invalid)

    @patch("tensorflow.config.list_logical_devices", return_value=[])
    @patch("libs.model.sp.SentencePieceProcessor", return_value=range(8))
    def test_training(self, _codec, _devices):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            paths = [
                p / name
                for name in (
                    "x.npz",
                    "y.npy",
                    "sp.model",
                    "model.keras",
                    "metadata.json",
                )
            ]
            sparse.save_npz(paths[0], sparse.eye(32, format="csr", dtype=np.float32))
            np.save(paths[1], np.arange(32, dtype=np.int32) % 8)
            for name, expected in [
                ("none", "GlorotUniform"),
                ("HeNormal", "HeNormal"),
                ("Orthogonal", "Orthogonal"),
                ("LSUV,LayerNormalization,Dropout", "Orthogonal"),
                ("LSUV,ELM,LayerNormalization", "Orthogonal"),
            ]:
                state = model.train(
                    *paths,
                    epochs=1,
                    hidden_param=[(16, "relu"), (8, "relu")],
                    learn_options=model.parse_learn_options(name)
                )
                self.assertEqual("elm" in state, "ELM" in name)
                saved = keras.models.load_model(paths[3])
                dense = [l for l in saved.layers if isinstance(l, keras.layers.Dense)]
                self.assertEqual(
                    [type(l.kernel_initializer).__name__ for l in dense],
                    [expected, expected, "GlorotUniform"],
                )
            self.assertEqual(len(state["lsuv"]), 2)
            self.assertTrue(all(r["converged"] for r in state["lsuv"]))
            self.assertEqual(state["epoch0"]["samples"], 32)
            self.assertEqual(state["elm"]["samples"], 32)
            state["epochs"] = 2
            paths[4].write_text(json.dumps(state))
            with patch.object(model, "_lsuv", side_effect=AssertionError), patch.object(
                model.elm, "initialize", side_effect=AssertionError
            ):
                resumed = model.train(
                    *paths, resume=True, learn_options=model.parse_learn_options("lsuv,elm")
                )
            self.assertEqual(resumed["epoch0"], state["epoch0"])
            self.assertEqual(resumed["elm"], state["elm"])
            self.assertEqual(resumed["lsuv"], state["lsuv"])
            self.assertEqual(len(resumed["history"]), 2)
            self.assertEqual(
                int(keras.models.load_model(paths[3]).optimizer.iterations.numpy()), 2
            )

    def test_elm_matches_dense_ridge(self):
        net = keras.Sequential([
            keras.Input((3,)),
            keras.layers.Dense(4, activation="relu"),
            keras.layers.LayerNormalization(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(3, activation="softmax"),
        ])
        x = np.random.default_rng(42).normal(size=(11, 3)).astype(np.float32)
        y = np.arange(len(x)) % 3
        hidden = keras.Model(net.inputs[0], net.layers[-1].input)
        before = hidden.get_weights()
        h = np.column_stack([hidden(x, training=False).numpy(), np.ones(len(x))])
        expected = np.linalg.solve(
            h.T @ h + np.diag([0.1] * 4 + [0]), h.T @ np.eye(3)[y]
        )
        model.elm.initialize(net, sparse.csr_matrix(x), y, batch_size=5, ridge=0.1)
        np.testing.assert_allclose(
            np.vstack(net.layers[-1].get_weights()), expected, atol=1e-5
        )
        for old, new in zip(before, hidden.get_weights()):
            np.testing.assert_array_equal(old, new)

    def test_epoch_zero_includes_partial_batch_without_updates(self):
        net = keras.Sequential([
            keras.Input((2,)),
            keras.layers.Dropout(0.9),
            keras.layers.Dense(2, activation="softmax", kernel_initializer="identity"),
        ])
        net.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        x = np.array([[2, 0], [0, 2], [1, 0]], dtype=np.float32)
        y = np.array([0, 1, 1], dtype=np.int32)
        before = net.get_weights()
        result = model._evaluate_initial(net, sparse.csr_matrix(x), y, 2)
        self.assertAlmostEqual(result["accuracy"], 2 / 3, places=6)
        expected = -np.log(net(x, training=False).numpy()[np.arange(3), y]).mean()
        self.assertAlmostEqual(result["loss"], float(expected), places=6)
        self.assertEqual(int(net.optimizer.iterations.numpy()), 0)
        for old, new in zip(before, net.get_weights()):
            np.testing.assert_array_equal(old, new)
