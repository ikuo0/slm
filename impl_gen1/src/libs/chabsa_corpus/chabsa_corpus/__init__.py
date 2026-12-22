"""正規化済み SQLite の chABSA 文書から SentencePiece 用コーパスを作る。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

__all__ = [
    "DEFAULT_BOS_TOKEN",
    "DEFAULT_EOS_TOKEN",
    "DEFAULT_NEWLINE_TOKEN",
    "get_special_tokens",
    "iter_documents",
    "build_corpus",
]

DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_NEWLINE_TOKEN = "<n>"


def get_special_tokens(
    newline_token: str = DEFAULT_NEWLINE_TOKEN,
    bos_token: str = DEFAULT_BOS_TOKEN,
    eos_token: str = DEFAULT_EOS_TOKEN,
) -> list[str]:
    """SentencePiece の user_defined_symbols に渡す特殊記号の一覧を返す。"""
    tokens: list[str] = []
    for t in (bos_token, eos_token, newline_token):
        if t and t not in tokens:
            tokens.append(t)
    return tokens


def iter_documents(input_db: str | Path) -> Iterator[list[str]]:
    """texts の1行を1文書とし、空行を除いた本文を登録順に返す。"""
    path = Path(input_db).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"impl_preprocessing の SQLite がありません: {path}")
    found = False
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for (text,) in db.execute(
            "SELECT normalized FROM texts WHERE source_category = ? ORDER BY id",
            ("chabsa_data",),
        ):
            lines = [line for line in text.splitlines() if line.strip()]
            if lines:
                found = True
                yield lines
    if not found:
        raise ValueError(f"chABSA の正規化済み本文がありません: {path}")


def build_corpus(
    input_db: str | Path,
    out_corpus_file: str | Path,
    *,
    newline_token: str = DEFAULT_NEWLINE_TOKEN,
    bos_token: str = DEFAULT_BOS_TOKEN,
    eos_token: str = DEFAULT_EOS_TOKEN,
) -> dict:
    """1文書を <s> と </s> で囲み、文区切りを <n> と改行で表す。"""
    out_corpus_file = Path(out_corpus_file)
    if out_corpus_file.resolve() == Path(input_db).resolve():
        raise ValueError("SQLite とコーパスは別のファイルを指定してください")
    num_documents = num_sentences = 0
    out_corpus_file.parent.mkdir(parents=True, exist_ok=True)
    with out_corpus_file.open("w", encoding="utf-8") as fout:
        for lines in iter_documents(input_db):
            body = (newline_token + "\n").join(lines)
            fout.write(f"{bos_token}{body}{eos_token}\n")
            num_documents += 1
            num_sentences += len(lines)

    return {
        "num_documents": num_documents,
        "num_sentences": num_sentences,
        "num_lines": num_sentences,
        "special_tokens": get_special_tokens(
            newline_token=newline_token,
            bos_token=bos_token,
            eos_token=eos_token,
        ),
    }
