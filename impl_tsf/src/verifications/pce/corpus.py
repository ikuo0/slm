"""Prepare the shared corpus and lossless token-to-document mapping."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import sentencepiece as sp

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "_data/impl_tsf/verifications"
DB = ROOT / "_data/impl_preprocessing/texts.sqlite3"
VOCAB = {"chabsa": 8192, "livedoor": 24576}


def prepare(name, output=OUT, db=DB):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    category = "chabsa_data" if name == "chabsa" else name
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as con:
        docs = dict(con.execute(
            "SELECT source_key,text FROM texts WHERE source_category=? ORDER BY source_key",
            (category,)))
    if not docs:
        raise ValueError(f"No documents for {category}")
    (folder / "documents.json").write_text(json.dumps(docs, ensure_ascii=False))
    sp.SentencePieceTrainer.train(
        sentence_iterator=(line for doc in docs.values() for line in doc.splitlines()),
        model_prefix=str(folder / "tokenizer"), vocab_size=VOCAB[name],
        normalization_rule_name="identity", remove_extra_whitespaces=False,
        add_dummy_prefix=False, hard_vocab_limit=False, character_coverage=1.0,
        shuffle_input_sentence=False, num_threads=1, minloglevel=2)
    tokenizer = sp.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
    tokens = tokenizer.encode(list(docs.values()), num_threads=6)
    offsets = np.cumsum([0] + list(map(len, tokens)))
    np.save(folder / "offsets.npy", offsets)
    np.save(folder / "ids.npy", np.concatenate(tokens).astype(np.int32))
    print(name, len(docs), offsets[-1], flush=True)


# The marked common prefix or two flanks are fixed before ranking.
PHRASES = {
    "chabsa": [
        "当連結会計年度における|わが国経済は、政府の経済政策",
        "当社グループ|を取り巻く環境は、実質賃金",
        "このような状況|のもと、当社グループは",
        "売上高は|422億96百万円",
        "営業利益は|４億84百万円",
        "により、|販管費は前年並み|となりました",
        "を中心に|販売が堅調に|推移しました",
        "前期比|3.5|％増",
        "においては、|取引先の見直し等|により",
        "の影響で|一時的に減少|しました",
    ],
    "livedoor": [
        "スマートフォン|はどんどんシェアを伸ばして",
        "インターネット|等で検索すれば",
        "今回紹介|した2冊はWEBサイト",
        "日本では|35歳を過ぎると高齢出産",
        "写真を|掲載する芸能人が多く",
        "にとって|の「素敵なトイレ」|とは",
        "を使って|世の中を元気に|する",
        "という|楽しさ|がある",
        "のために|ダイエットを|する",
        "を利用|することが|できる",
    ],
}


def samples(name, docs, tokenizer, offsets, ids):
    from bisect import bisect_right, bisect_left
    for i, pattern in enumerate(PHRASES[name]):
        phrase = pattern.replace("|", "")
        doc = next(j for j, text in enumerate(docs) if phrase in text)
        text = docs[doc]
        pos = text.index(phrase)
        pieces, bounds = tokenize(tokenizer, text)
        start = bisect_right(bounds[1:], pos)
        end = bisect_left(bounds[:-1], pos + len(phrase))
        query = [p.id for p in pieces[start:end]]
        origin = int(offsets[doc]) + start
        if not np.array_equal(query, ids[origin:origin+len(query)]):
            raise ValueError(f"Token mismatch: {pattern}")
        yield dict(sample=f"{name}-{i+1:02}", group="前方" if i < 5 else "両辺",
                   pattern=pattern, doc=doc, start=start, end=end, origin=origin,
                   text=text[bounds[start]:bounds[end]], ids=query)


def tokenize(tokenizer, text):
    pieces = tokenizer.encode(text, return_type="proto").pieces
    bounds = np.cumsum([0] + [len(p.surface) for p in pieces])
    if bounds[-1] != len(text):
        raise ValueError("Cannot align raw text")
    return pieces, bounds
