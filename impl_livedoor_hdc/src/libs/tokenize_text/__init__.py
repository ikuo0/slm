"""正規化済み文書から語彙と文書別ID列を作る。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import sentencepiece as sp

WINDOW = 32


def encode_context(codec: sp.SentencePieceProcessor, text: str) -> list[int]:
    """文書とプロンプトに共通の開始記号列を付ける。"""
    return [codec.bos_id()] * WINDOW + codec.encode(
        "<n>".join(text.strip().splitlines())
    )


def run(
    input_db: Path, output_tokens: Path, output_sp: Path, vocab_size: int = 4096
) -> dict:
    with closing(
        sqlite3.connect(input_db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            "SELECT source_key, normalized FROM texts WHERE source_category=? ORDER BY id",
            ("livedoor",),
        ).fetchall()
    docs = {key: text.strip() for key, text in rows if text.strip()}
    if not docs:
        raise ValueError("livedoor の正規化済み文書がありません")
    fit_tokenizer(docs, output_sp, vocab_size)
    codec = sp.SentencePieceProcessor(model_file=str(output_sp))
    data = tokenize_documents(codec, docs)
    output_tokens.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    return dict(
        documents=len(docs), tokens=sum(map(len, data["documents"].values())), vocab=len(codec)
    )


def fit_tokenizer(docs, output_sp, vocab_size):
    with output_sp.open("wb") as writer:
        sp.SentencePieceTrainer.train(
            sentence_iterator=(
                line for doc in docs.values() for line in doc.splitlines()
            ),
            model_writer=writer,
            vocab_size=vocab_size,
            character_coverage=1.0,
            hard_vocab_limit=False,
            user_defined_symbols=["<n>"],
            shuffle_input_sentence=False,
            max_sentence_length=65536,
            minloglevel=1,
        )


def tokenize_documents(codec, docs):
    tokens = {
        key: encode_context(codec, doc) + [codec.eos_id()] for key, doc in docs.items()
    }
    return dict(vocab=len(codec), bos=codec.bos_id(), eos=codec.eos_id(), documents=tokens)
