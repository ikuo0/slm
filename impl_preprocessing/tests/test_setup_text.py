import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROCESS = Path(__file__).resolve().parents[1] / "src/process/setup_text"


class SetupTextTest(unittest.TestCase):
    def test_normalized_newlines(self):
        from impl_preprocessing.src.libs.text_normalizer import normalize_text

        for breaks in ("\n", "\n\n", "\n\n\n", "\n" * 91, "\r\n\r\n\n\r"):
            with self.subTest(breaks=breaks):
                expected = "\n" if breaks == "\n" else "\n\n"
                self.assertEqual(normalize_text("前" + breaks + "後"), "前" + expected + "後")
        self.assertEqual(normalize_text("前\r\n中\r後"), "前\n中\n後")

    def test_import_and_rebuild(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "out/texts.sqlite3"
            command = [sys.executable, str(PROCESS), "--samples", str(root), "--db", str(db)]
            book = root / "aozora/cards/001/files/5_ruby/5_ruby.txt"
            report = root / "chabsa_data/data/e00008_ann.json"
            news = root / "livedoor/text/dokujo-tsushin/dokujo-tsushin-123.txt"
            for path in (book, report, news):
                path.parent.mkdir(parents=True)
            book.write_bytes("青空abc".encode("shift_jis"))
            report.write_text(json.dumps({
                "header": {"document_id": "E00008"},
                "sentences": [{"sentence": "一文目"}, {"sentence": "二文目"}],
            }), encoding="utf-8")
            news.write_text("https://example.org/\n2012-01-01\n見出し\n記事", encoding="utf-8")
            news.with_name("LICENSE.txt").touch()

            def rows():
                connection = sqlite3.connect(db)
                try:
                    return connection.execute(
                        "SELECT id, source_category, source_key, source_path, text, normalized, "
                        "created_at IS NOT NULL FROM texts ORDER BY id"
                    ).fetchall()
                finally:
                    connection.close()

            expected = [
                (1, "aozora", "aozora-001-5_ruby", str(book), "青空abc", "青空ＡＢＣ", 1),
                (2, "chabsa_data", "chABSA-E00008-e00008_ann", str(report), "一文目\n二文目", "一文目\n二文目", 1),
                (3, "livedoor", "livedoor-dokujo-tsushin-123", str(news), "見出し\n記事", "見出し\n記事", 1),
            ]
            for _ in range(2):
                subprocess.run(command, check=True, stdout=subprocess.PIPE)
                self.assertEqual(rows(), expected)

            book.write_text("変更後", encoding="utf-8")
            news.unlink()
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(rows(), expected)
