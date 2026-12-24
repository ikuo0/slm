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
        for invalid in (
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
            ]:
                state = model.train(
                    *paths,
                    epochs=1,
                    hidden_param=[(16, "relu"), (8, "relu")],
                    learn_options=model.parse_learn_options(name)
                )
                saved = keras.models.load_model(paths[3])
                dense = [l for l in saved.layers if isinstance(l, keras.layers.Dense)]
                self.assertEqual(
                    [type(l.kernel_initializer).__name__ for l in dense],
                    [expected, expected, "GlorotUniform"],
                )
            self.assertEqual(len(state["lsuv"]), 2)
            self.assertTrue(all(r["converged"] for r in state["lsuv"]))
            state["epochs"] = 2
            paths[4].write_text(json.dumps(state))
            with patch.object(model, "_lsuv", side_effect=AssertionError):
                resumed = model.train(
                    *paths, resume=True, learn_options=model.parse_learn_options("lsuv")
                )
            self.assertEqual(resumed["lsuv"], state["lsuv"])
            self.assertEqual(len(resumed["history"]), 2)
            self.assertEqual(
                int(keras.models.load_model(paths[3]).optimizer.iterations.numpy()), 2
            )
