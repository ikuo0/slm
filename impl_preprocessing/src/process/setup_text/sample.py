"""texts テーブルからランダムに抽出したレコードをタブ区切りで表示する。"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CATEGORIES = {"aozora": "aozora", "livedoor": "livedoor", "chabsa": "chabsa_data"}
ESCAPES = str.maketrans({"\\": "\\\\", "\t": "\\t", "\r": "\\r", "\n": "\\n"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", choices=CATEGORIES, help="省略時は全カテゴリから抽出")
    parser.add_argument("--count", type=int, default=10, help="表示件数（既定値 10）")
    parser.add_argument("--db", type=Path, default=ROOT / "_data/impl_preprocessing/texts.sqlite3")
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count には 0 以上の整数を指定してください")

    # 長い本文をソートせず、抽出した ID のレコードだけを読み込む。
    selection = "SELECT id FROM texts"
    params = []
    if args.type:
        selection += " WHERE source_category = ?"
        params.append(CATEGORIES[args.type])
    selection += " ORDER BY random() LIMIT ?"
    params.append(args.count)

    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for row in db.execute(f"SELECT * FROM texts WHERE id IN ({selection})", params):
            print("\t".join(str(value).translate(ESCAPES) for value in row))


if __name__ == "__main__":
    main()
