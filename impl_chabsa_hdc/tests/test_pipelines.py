"""SR の単独起動と一括実行の引き継ぎを確認する。"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sentencepiece as sp
from scipy import sparse
from libs.model import DEFAULT_BATCH_SIZE, predict

from pipelines import SR0000, SR1000, SR1100, SR8000, SR8100
from pipelines.common import main


class PipelineTest(unittest.TestCase):
    def test_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            db = base / "sample.db"
            conn = sqlite3.connect(db)
            with conn:
                conn.execute(
                    "CREATE TABLE texts(id INTEGER, source_category, source_key, normalized)"
                )
                conn.execute(
                    "INSERT INTO texts VALUES(1, 'chabsa_data', 'a', '当社の売上高')"
                )
                conn.execute(
                    "INSERT INTO texts VALUES(2, 'other', 'b', '対象外の記事')"
                )
            conn.close()
            options = ["--output-directory", tmp]
            start = options + ["--input-db", str(db)]
            main("SR0000", SR0000.run, start)
            main("SR1000", SR1000.run, options)
            main(
                "SR1100",
                SR1100.run,
                options + ["--hdc-dim", "4000", "--hdc-context-length", "2"],
            )
            paths = json.loads((base / "SR1100/context.json").read_text())
            self.assertEqual(paths["db"], str(db))
            self.assertTrue(Path(paths["x"]).is_file())

            # 同じ文脈の学習行と推定入力が、HDC を含めて一致すること。
            codec = sp.SentencePieceProcessor(model_file=paths["sp"])
            documents = json.loads(Path(paths["tokens"]).read_text())["documents"]
            self.assertEqual(set(documents), {"a"})
            ids = documents["a"]
            body = codec.encode("当社の売上高")
            self.assertEqual(ids, [codec.bos_id()] * 32 + body + [codec.eos_id()])
            np.testing.assert_array_equal(np.load(paths["y"]), ids[32:])
            x = sparse.load_npz(paths["x"])
            self.assertEqual(x.shape[1], len(codec) + 4000)
            with np.load(paths["basis"]) as basis:
                self.assertEqual(int(basis["hdc_context_length"]), 2)
            from tensorflow import keras

            with patch.object(keras.models, "load_model") as load:
                model = load.return_value
                model.return_value.numpy.return_value = np.zeros((1, len(codec)))
                for prompt, index in [("", 0), ("当社の売上高", len(body))]:
                    predict(
                        base / "model.keras",
                        Path(paths["sp"]),
                        Path(paths["basis"]),
                        base / "prediction.json",
                        prompt,
                    )
                    np.testing.assert_array_equal(
                        model.call_args.args[0], x[index].toarray()
                    )

            # 学習を省いて SR8000 の呼び出し順と記録だけを確認する。
            with patch("pipelines.SR8000.execute") as execute:
                main("SR8000", SR8000.run, start)
                args = execute.call_args.args[2]
                self.assertEqual(args.hdc_dim, 0)
                self.assertEqual(args.batch_size or DEFAULT_BATCH_SIZE, 8192)
                self.assertEqual(
                    [call.args[0] for call in execute.call_args_list],
                    ["SR0000", "SR1000", "SR1100", "SR2000"],
                )
            timing = json.loads((base / "SR8000/metadata.json").read_text())
            self.assertEqual(set(timing), {"start", "end", "seconds"})

    def test_training_and_top_n(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            options = ["--output-directory", tmp]
            for name in ("x", "y", "sp", "basis", "model"):
                (base / name).touch()
            paths = {k: str(base / k) for k in ("x", "y", "sp", "basis", "model")}
            directory = base / "SR2000"
            directory.mkdir()
            paths["model"] = str(directory / "model.keras")
            (directory / "model.keras").touch()
            (directory / "context.json").write_text(json.dumps(paths))
            with patch("libs.model.train", return_value={}), patch(
                "libs.model.predict"
            ) as predict_mock:
                main("SR8000", SR8000.run, options + ["--resume"])
                predict_mock.assert_not_called()
            with patch("libs.model.sp.SentencePieceProcessor") as codec, patch(
                "libs.model._inference"
            ) as inference, patch("builtins.print") as display:
                codec.return_value.encode.return_value = [3]
                codec.return_value.id_to_piece.side_effect = str
                inference.return_value = (
                    lambda: None,
                    lambda ctx: np.array([0.1, 0.6, 0.3]),
                )
                main(
                    "SR8100", SR8100.run, options + ["--prompt", "当社", "--top-n", "2"]
                )
                self.assertEqual(display.call_count, 2)
            result = json.loads((base / "SR8100/predictions.json").read_text())
            self.assertEqual([item["id"] for item in result["top"]], [1, 2])
            self.assertFalse((base / "SR8100/generated.txt").exists())
