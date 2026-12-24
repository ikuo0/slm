import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sentencepiece as sp


class SearchVocabTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "texts.sqlite3"
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE texts(id INTEGER, source_category, normalized)")
            db.executemany(
                "INSERT INTO texts VALUES(?,?,?)",
                [
                    (1, "test", "赤青黄緑白黒紫橙\n\n赤緑黄青"),
                    (2, "other", "対象外"),
                    (3, "test", "青赤緑黄紫白黒橙"),
                ],
            )

    def invoke(self, *options):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "impl_preprocessing.src.process.search_vocab",
                "--input-sqlite-file",
                str(self.db),
                "--source-category",
                "test",
                "--output-log-file",
                str(self.root / "out/log.txt"),
                "--output-json-file",
                str(self.root / "out/results.json"),
                "--models-dir",
                str(self.root / "models"),
                *options,
            ],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            capture_output=True,
        )

    def test_search(self):
        run = self.invoke(
            "--vocab-size-start",
            "12",
            "--vocab-size-end",
            "14",
            "--vocab-size-exponent",
            "1.001",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads((self.root / "out/results.json").read_text())
        self.assertEqual(data["corpus"], dict(documents=2, lines=3, chars=20))
        self.assertEqual(data["skipped_trials"][0]["vocab_size"], 12)
        self.assertEqual([t["vocab_size"] for t in data["trials"]], [13, 14, 15])
        best = max(data["trials"], key=lambda t: t["appropriateness_score"])
        self.assertEqual(data["selected_trial"], best)
        for t in data["trials"]:
            self.assertTrue(Path(t["vocab_file"]).is_file())
            self.assertEqual(
                len(sp.SentencePieceProcessor(model_file=t["model_file"])),
                t["vocab_size"],
            )
        self.assertIn("選定語彙数", (self.root / "out/log.txt").read_text())

    def test_invalid_exponent(self):
        self.assertNotEqual(self.invoke("--vocab-size-exponent", "1").returncode, 0)

    def test_no_viable_size(self):
        run = self.invoke("--vocab-size-start", "2", "--vocab-size-end", "2")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("学習可能な候補がありません", run.stderr)
