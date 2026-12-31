import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

from libs.features.columns import load_features
from libs.features.gen4 import SplitContext
from libs.features.gen7 import fit_columns, fit_idf, write_split, WIDTHS
from pipelines import SR2000
from pipelines.common import main


class FeatureTest(unittest.TestCase):
    def test_cli_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a.npy", "b.npy", "y.npy", "sp"):
                (root / name).touch()
            (root / "SR2000").mkdir()
            (root / "SR2000/model.keras").touch()
            args = ["--output-directory", tmp]
            with patch("libs.model.train", return_value={}) as train:
                main("SR2000", SR2000.run, args + [
                    "--feature=" + tmp + "/b.npy", "--feature", tmp + "/a.npy",
                    "--input-y", tmp + "/y.npy", "--input-sp", tmp + "/sp"])
                main("SR2000", SR2000.run, args + ["--resume"])
                for call in train.call_args_list:
                    self.assertEqual(call.args[0], [root / "b.npy", root / "a.npy"])
            meta = json.loads((root / "SR2000/metadata.json").read_text())
            self.assertEqual(len(meta["inputs"]), 4)

    def test_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.npy", Path(tmp) / "b.npz"
            np.save(a, [[1], [2]])
            sparse.save_npz(b, sparse.csr_matrix([[3, 4], [5, 6]]))
            x = load_features([a, b])
            np.testing.assert_array_equal(x[[1, 0, 1]].toarray(),
                                          [[2, 5, 6], [1, 3, 4], [2, 5, 6]])
            np.save(Path(tmp) / "bad.npy", [[1]])
            with self.assertRaises(ValueError):
                load_features([b, Path(tmp) / "bad.npy"])

    def test_shared_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            doc = [1] * 32 + [3, 1003, 4, 5] * 70 + [2]
            data = dict(vocab=1100, bos=1, eos=2, documents={"a": doc, "b": [1]*32+[4, 2]})
            columns = fit_columns(data, shared)
            idf = fit_idf(data, 32)
            write_split(root, "train", data, columns, idf)
            train = shared / "train"
            np.testing.assert_array_equal(np.load(train / "y.npy"), doc[32:] + [4, 2])
            for name, width in WIDTHS.items():
                x = load_features([train / "recent.npz", root / name / "train/tfidf.npz",
                                   train / "ratio6.npy"])
                config = dict(bos=1, eos=2, recent_length=32, weight="inverse",
                              recent_feature="sum", past_feature=f"tfidf{width}",
                              past_length="all", past_normalize="l2", length_ratio6=True,
                              columns=columns[name].tolist())
                ctx = SplitContext(np.empty((1100, 0)), None, config, idf)
                expected = ctx.row()
                np.testing.assert_allclose(x[[281]].toarray()[0], expected)
                for i, token in enumerate(doc[32:]):
                    if i in (0, 32, 33, 127, 255, 256, 280):
                        np.testing.assert_allclose(x[[i]].toarray()[0], ctx.row(), atol=1e-6)
                    ctx.add(token)

    @patch("tensorflow.config.list_logical_devices", return_value=[])
    @patch("libs.model.sp.SentencePieceProcessor", return_value=range(3))
    def test_train_and_restore_columns(self, codec, devices):
        from libs.model import train
        from tensorflow import keras

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = [root / "a.npy", root / "b.npz"]
            np.save(features[0], np.ones((8, 2), dtype=np.float32))
            sparse.save_npz(features[1], sparse.eye(8, format="csr", dtype=np.float32))
            np.save(root / "y.npy", np.arange(8, dtype=np.int32) % 3)
            args = [root / n for n in ("y.npy", "sp", "model.keras", "meta.json")]
            state = train(features, *args, epochs=1, hidden_param=[(4, "relu")])
            self.assertEqual(state["features"], list(map(str, features)))
            self.assertEqual(keras.models.load_model(args[2]).input_shape[-1], 10)
            state["epochs"] = 2
            args[3].write_text(json.dumps(state))
            resumed = train(None, *args, resume=True)
            self.assertEqual(len(resumed["history"]), 2)
