"""SQLite の文書選択と特徴量の境界を確認する。"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import sentencepiece as sp

LIBS = Path(__file__).resolve().parents[1] / "src" / "libs"
for name in ("chabsa_corpus", "weighted_onehot"):
    sys.path.insert(0, str(LIBS / name))

from chabsa_corpus import build_corpus, iter_documents
from weighted_onehot import VocabTokenizer, build_xy_from_db


class SQLiteCorpusTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.db = self.base / "texts.sqlite3"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE texts(id INTEGER, source_category, normalized)")
            db.executemany(
                "INSERT INTO texts VALUES (?, ?, ?)",
                [
                    (3, "chabsa_data", "丙"),
                    (2, "livedoor", "除外"),
                    (1, "chabsa_data", "甲\r\n\n乙"),
                    (4, "chabsa_data", "  \n"),
                ],
            )

    def test_corpus_and_windows(self) -> None:
        corpus = self.base / "corpus.txt"
        stats = build_corpus(self.db, corpus)
        self.assertEqual(corpus.read_text(), "<s>甲<n>\n乙</s>\n<s>丙</s>\n")
        self.assertEqual(stats["num_documents"], 2)
        prefix = self.base / "sp"
        sp.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(prefix),
            model_type="char",
            vocab_size=32,
            bos_id=-1,
            eos_id=-1,
            user_defined_symbols=stats["special_tokens"],
            add_dummy_prefix=False,
            minloglevel=2,
        )
        tokenizer = VocabTokenizer(prefix.with_suffix(".vocab"))
        x, y, counts = build_xy_from_db(self.db, tokenizer)
        expected = ["甲", "<n>", "乙", "</s>", "丙", "</s>"]
        np.testing.assert_array_equal(y, [tokenizer.token_to_id(t) for t in expected])
        self.assertEqual(counts["num_sentences"], 3)
        self.assertEqual((x[0] != x[4]).nnz, 0)
        self.assertEqual(x[0].nnz, 1)
        self.assertAlmostEqual(
            x[0, tokenizer.token_to_id("<s>")],
            sum(1 / d for d in range(1, 33)),
            places=5,
        )

    def test_missing_and_empty(self) -> None:
        missing = self.base / "missing.db"
        with self.assertRaises(FileNotFoundError):
            list(iter_documents(missing))
        self.assertFalse(missing.exists())
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("DELETE FROM texts WHERE source_category='chabsa_data'")
        with self.assertRaisesRegex(ValueError, "chABSA"):
            list(iter_documents(self.db))
