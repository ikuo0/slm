"""サンプルの原文と正規化済み本文を SQLite に格納する。"""

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

from libs.text_normalizer import normalize_text
from libs.text_sources import documents


def setup_text(samples: Path, database: Path) -> dict[str, int]:
    database.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with closing(sqlite3.connect(database)) as db, db:
        # DDL も含めて失敗時に以前のテーブルに戻す。
        db.execute("BEGIN")
        db.execute("DROP TABLE IF EXISTS texts")
        db.execute("""
            CREATE TABLE texts (
                id INTEGER PRIMARY KEY,
                source_category TEXT NOT NULL,
                source_key TEXT NOT NULL UNIQUE,
                source_path TEXT NOT NULL,
                text TEXT NOT NULL,
                normalized TEXT NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        for category in ("aozora", "chabsa_data", "livedoor"):
            count = 0
            for key, path, text in documents(samples, category):
                db.execute("""
                    INSERT INTO texts (source_category, source_key, source_path, text, normalized)
                    VALUES (?, ?, ?, ?, ?)
                """, (category, key, str(path), text, normalize_text(text)))
                count += 1
            if not count:
                raise ValueError(f"対象ファイルがありません: {samples / category}")
            counts[category] = count
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT / "samples")
    parser.add_argument("--db", type=Path, default=ROOT / "_data/impl_preprocessing/texts.sqlite3",
                        help="出力先（既存の texts テーブルは再作成）")
    args = parser.parse_args()
    print(args.db, setup_text(args.samples.resolve(), args.db))
