"""Run from the repository root with python impl_tsf/src/verifications/pce/run.py."""
import argparse
import csv
import json
import os
from functools import lru_cache
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import sentencepiece as sp

from corpus import DB, OUT, VOCAB, prepare, samples, tokenize
from evaluate import evaluate, index, read, key
from features import basis, tables
from search import rank, scores


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(name, folder, factory=None):
    docs = json.loads((folder / "documents.json").read_text())
    keys, texts = list(docs), list(docs.values())
    tokenizer = sp.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
    offsets = np.load(folder / "offsets.npy")
    ids = np.load(folder / "ids.npy")
    queries = list(samples(name, texts, tokenizer, offsets, ids))
    for q in queries:
        q["document"] = keys[q["doc"]]
    (folder / "samples.json").write_text(json.dumps(queries, ensure_ascii=False, indent=2))

    @lru_cache(maxsize=128)
    def boundaries(doc):
        return tokenize(tokenizer, texts[doc])[1]

    def candidate(pos, q):
        doc = int(np.searchsorted(offsets, pos, side="right") - 1)
        start = pos - int(offsets[doc])
        length = len(q["ids"])
        end = start + length
        bounds = boundaries(doc)
        a, b = bounds[start], bounds[end]
        text = texts[doc]
        return dict(document=keys[doc], start=start, end=end,
                    before=text[max(0,a-16):a], match=text[a:b], after=text[b:b+16],
                    self=int(pos == q["origin"]),
                    identical=int(np.array_equal(ids[pos:pos+length], q["ids"])),
                    overlap=int(abs(pos-q["origin"]) < length))

    raw, review, summary = [], [], []
    variants = factory(ids, offsets, len(tokenizer)) if factory else tables(ids, offsets, basis(len(tokenizer)))
    for method, table in variants:
        print(name, method, flush=True)
        table = table.astype(np.float32)
        np.save(folder / f"{method}.table.npy", table)
        path = folder / f"{method}.npy"
        np.save(path, table[ids])
        features = np.load(path, mmap_mode="r")
        for q in queries:
            query = table[q["ids"]].astype(float)
            values = scores(features, query, offsets)
            first, extra, stats = rank(values, ids, q["origin"], len(query))
            common = dict(sample=q["sample"], group=q["group"], method=method,
                          query=q["text"], focus=q["pattern"])
            summary.append(dict(**common, dim=table.shape[1], length=len(query), **stats))
            for dest, positions in ((raw, first), (review, extra)):
                for i, pos in enumerate(positions, 1):
                    dest.append(dict(**common, rank=i, cosine=values[pos], **candidate(pos, q)))
    write(folder / "summary.csv", summary)
    write(folder / "top10.csv", raw)
    write(folder / "review9.csv", review)
    report(folder, queries, raw, review, summary)
    if any(s["self_rank"] != 1 or abs(s["self_score"]-1) > 1e-5 for s in summary):
        raise ValueError(f"Check {folder}/summary.csv")


def report(folder, queries, raw, review, summary):
    lines = [f"# {folder.name} 類似トークン列の検索", "",
             "位置は文書内のトークン番号（0始まり、終了位置を含まない）。縦線は注目箇所の区切り。", ""]
    for q in queries:
        sample = q["sample"]
        lines += [f"## {sample}　{q['group']}　{q['text']}", "",
                  f"注目箇所　{q['pattern']}　原文　{q['document']} [{q['start']}, {q['end']})", ""]
        for s in summary:
            if s["sample"] != sample:
                continue
            lines += [f"### {s['method']}", "",
                      f"ランダム中央値 {s['random_median']:.4f}　自己と同点の同一列 {s['same_ties']} 件、異なる列 {s['other_ties']} 件", "",
                      "|順位|類似度|区分|前後の文脈と検索範囲|文書・位置|", "|---:|---:|---|---|---|"]
            for r in raw:
                if r["sample"] != sample or r["method"] != s["method"]:
                    continue
                tag = "自己" if r["self"] else "同一列" if r["identical"] else "重複範囲" if r["overlap"] else ""
                text = f"{r['before']} **{r['match']}** {r['after']}".replace("\n","↵").replace("|","｜")
                lines.append(f"|{r['rank']}|{r['cosine']:.6f}|{tag}|{text}|{r['document']} [{r['start']}, {r['end']})|")
            lines.append("")
    (folder / "top10.md").write_text("\n".join(lines))
    blind = {}
    for r in review:
        candidate_key = key(r)
        blind[candidate_key] = {k:r[k] for k in ("sample","focus","query","document","start","end","before","match","after")}
        blind[candidate_key]["score"] = ""
    rows = list(blind.values())
    np.random.default_rng(42).shuffle(rows)
    rows.sort(key=lambda row:row["sample"])
    target = folder / "blind.csv"
    if target.exists():
        old = {key(r): r for r in read(target)}
        for row in rows:
            previous = old.get(tuple(map(str, key(row))))
            if previous and all(previous[k] == row[k] for k in ("query","match","focus")):
                row["score"] = previous["score"]
        if any(r["score"] for r in old.values()):
            from shutil import copyfile
            from time import time_ns
            copyfile(target, folder / f"blind-{time_ns()}.csv")
    write(target, rows)
    evaluate(folder, summary[0]["method"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="Reuse tokenized documents")
    parser.add_argument("--corpus", choices=VOCAB)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--db", type=Path, default=DB)
    args = parser.parse_args()
    for name in ([args.corpus] if args.corpus else VOCAB):
        if not args.reuse:
            prepare(name, args.output, args.db.resolve())
        run(name, args.output / name)
    index(args.output)
