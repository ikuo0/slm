"""Gen7 の共通特徴と条件別の過去特徴を記事順に同時作成する。"""
import argparse
import json
import sqlite3
from contextlib import closing, ExitStack
from pathlib import Path

import numpy as np
import sentencepiece as sp
from scipy import sparse

from ..tokenize_text import WINDOW, fit_tokenizer, tokenize_documents
from .gen4 import RATIO6_SCALE, Segment
from .gen5 import HashHistory, fit_idf

WIDTHS = {"G7-REF": 4000, **{f"G7-{key}": 1000 for key in "ABCDE"}}


def fit_columns(train, shared):
    vocab = train["vocab"]
    counts = np.zeros(vocab, dtype=np.int64)
    for ids in train["documents"].values():
        counts += np.bincount(ids[WINDOW:-1], minlength=vocab)
    ranked = np.argsort(-counts, kind="stable")
    ranked = ranked[~np.isin(ranked, [train["bos"], train["eos"]])]
    perm = np.random.default_rng(42).permutation(vocab)
    np.save(shared / "frequency.npy", counts)
    np.save(shared / "ranking.npy", ranked)
    np.save(shared / "permutation.npy", perm)
    columns = {"G7-REF": np.arange(vocab) % 4000, "G7-A": np.arange(vocab) % 1000}
    for name, h in zip("BCDE", (0, 100, 250, 500)):
        dedicated = ranked[:h]
        rest = perm[~np.isin(perm, dedicated)]
        col = np.empty(vocab, dtype=np.int32)
        col[dedicated] = np.arange(h)
        col[rest] = h + np.arange(len(rest)) % (1000 - h)
        columns["G7-" + name] = col
    return columns


class BlockWriter:
    """Stream one CSR segment compatible with SplitMatrix."""
    def __init__(self, stack, path, n, width):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.values = stack.enter_context(path.with_suffix(".0.values").open("wb"))
        self.indices = stack.enter_context(path.with_suffix(".0.indices").open("wb"))
        self.ptr = np.zeros(n + 1, dtype=np.int64)
        self.rows = np.empty((256, width), dtype=np.float32)

    def flush(self, stop, normalize=False):
        size = (stop - 1) % len(self.rows) + 1
        rows = self.rows[:size]
        if normalize:
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            np.divide(rows, norms, out=rows, where=norms != 0)
        block = sparse.csr_matrix(rows)
        block.data.tofile(self.values)
        block.indices.tofile(self.indices)
        start = stop - size
        self.ptr[start + 1:stop + 1] = self.ptr[start] + block.indptr[1:].astype(np.int64)
        if stop == len(self.ptr) - 1:
            np.savez(self.path, segments=["sum"], widths=[rows.shape[1]], pointers=self.ptr[None])


def write_split(root, split, data, columns, idf):
    shared = root / "shared" / split
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "tokens.json").write_text(json.dumps(data, ensure_ascii=False))
    n = sum(len(ids) - WINDOW for ids in data["documents"].values())
    labels = np.lib.format.open_memmap(shared / "y.npy", "w+", np.int32, (n,))
    ratio = np.lib.format.open_memmap(shared / "ratio6.npy", "w+", np.float32, (n, 6))
    vectors = np.empty((data["vocab"], 0), dtype=np.int8)
    weights = 1 / np.arange(1, WINDOW + 1)
    with ExitStack() as stack:
        recent = BlockWriter(stack, shared / "recent.npz", n, data["vocab"])
        past = {k: BlockWriter(stack, root / k / split / "tfidf.npz", n, w)
                for k, w in WIDTHS.items()}
        row = 0
        for ids in data["documents"].values():
            window = Segment("sum", WINDOW, vectors, None, weights)
            for token in ids[:WINDOW]:
                window.add(token)
            histories = {k: HashHistory(w, idf, columns[k]) for k, w in WIDTHS.items()}
            for length, target in enumerate(ids[WINDOW:]):
                pos = row % len(recent.rows)
                labels[row] = target
                ratio[row] = np.minimum(length * RATIO6_SCALE, 0.25)
                recent.rows[pos] = window.row()
                for name, history in histories.items():
                    past[name].rows[pos] = history.state
                    if length >= WINDOW:
                        history.add(window.tokens[-1])
                window.add(target)
                row += 1
                if pos == len(recent.rows) - 1 or row == n:
                    recent.flush(row)
                    for writer in past.values():
                        writer.flush(row, normalize=True)


def prepare_corpus(db, root):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT source_key, normalized FROM texts "
                            "WHERE source_category='livedoor' ORDER BY source_key")
        docs = [(key, text.strip()) for key, text in rows if text.strip()]
    if len(docs) != 7367 or len(dict(docs)) != len(docs):
        raise ValueError("一意な livedoor 記事7,367件が必要です")
    order = np.random.default_rng(42).permutation(len(docs))
    train = dict(docs[i] for i in order[:6630])
    valid = dict(docs[i] for i in order[6630:])
    shared = root / "shared"
    shared.mkdir(parents=True, exist_ok=False)
    (shared / "split.json").write_text(json.dumps(dict(train=list(train), valid=list(valid))))
    fit_tokenizer(train, shared / "tokenizer.model", 24576)
    codec = sp.SentencePieceProcessor(model_file=str(shared / "tokenizer.model"))
    if len(codec) != 24576:
        raise ValueError("語彙数が24,576と一致しません")
    training = tokenize_documents(codec, train)
    columns = fit_columns(training, shared)
    idf = fit_idf(training, WINDOW)
    np.save(shared / "idf.npy", idf)
    return codec, training, valid, columns, idf


def prepare(db, root):
    codec, training, valid, columns, idf = prepare_corpus(db, root)
    shared = root / "shared"
    vectors = np.empty((len(codec), 0), dtype=np.int8)
    counts = np.load(shared / "frequency.npy")
    ranking = np.load(shared / "ranking.npy")
    for name, col in columns.items():
        folder = root / name
        folder.mkdir(exist_ok=True)
        h = {"G7-C": 100, "G7-D": 250, "G7-E": 500}.get(name, 0)
        stats = dict(dedicated=h, coverage=float(counts[ranking[:h]].sum() / counts.sum()),
                     top1000_columns=len(np.unique(col[ranking[:1000]])),
                     shared_occupancy=np.bincount(col, minlength=WIDTHS[name])[h:].tolist())
        (folder / "columns.json").write_text(json.dumps(stats))
        config = dict(recent_length=WINDOW, recent_feature="sum", weight="inverse",
                      past_feature=f"tfidf{WIDTHS[name]}", past_length="all",
                      past_normalize="l2", length_ratio6=True, columns=col.tolist(),
                      bos=codec.bos_id(), eos=codec.eos_id())
        np.savez(folder / "basis.npz", vectors=vectors, projection=vectors, idf=idf,
                 bos=codec.bos_id(), eos=codec.eos_id(), weight="inverse", split=json.dumps(config))
    for split, data in (("train", training), ("valid", tokenize_documents(codec, valid))):
        write_split(root, split, data, columns, idf)
        labels = np.load(shared / split / "y.npy", mmap_mode="r")
        body_size = len(labels) - len(data["documents"])
        stats = dict(vocab=len(codec), samples=len(labels), documents=len(data["documents"]),
                     unk_rate=float(np.count_nonzero(labels == codec.unk_id()) / body_size))
        (shared / split / "stats.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-db", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input_db, args.output_directory)
