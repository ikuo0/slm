"""One selected DWBoW+SH trial, sharing Gen7's corpus and G7-D history."""

import argparse
import csv
import json
import os
import re
import unicodedata
from pathlib import Path
from time import monotonic

import numpy as np
from features import CASES, make_basis, recent
from libs.features.columns import load_features
from libs.features.gen4 import RATIO6_SCALE
from libs.features.gen5 import HashHistory
from libs.features.gen7 import prepare_corpus, tokenize_documents
from scipy import sparse

ROOT = Path("_ex_data/impl_dwbow_sh").resolve()
SHARED = ROOT / "shared"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def write_blocks(path, blocks, width):
    ptr = [0]
    with (
        path.with_suffix(".0.values").open("wb") as values,
        path.with_suffix(".0.indices").open("wb") as indices,
    ):
        for block in blocks:
            block.data.astype("f4", copy=False).tofile(values)
            block.indices.astype("i4", copy=False).tofile(indices)
            ptr.extend(block.indptr[1:].astype("i8") + ptr[-1])
    np.savez(path, segments=["sum"], widths=[width], pointers=np.array(ptr)[None])
    return float(ptr[-1] / (len(ptr) - 1))


def past_blocks(docs, idf, columns):
    for ids in docs:
        n = len(ids) - 32
        state = np.zeros((n, 1000), dtype=np.float64)
        if n > 33:
            old = ids[32:-33]
            state[np.arange(33, n), columns[old]] = idf[old]
        block = state.cumsum(axis=0, out=state).astype("f4")
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        np.divide(block, norm, out=block, where=norm != 0)
        yield sparse.csr_matrix(block)


def corpus():
    if SHARED.exists():
        return
    import tempfile

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        codec, train, valid, columns, idf = prepare_corpus(
            Path("_data/impl_preprocessing/texts.sqlite3"), Path(temp)
        )
        folder = Path(temp) / "shared"
        np.save(folder / "past.npy", columns["G7-D"])
        for split, data in (
            ("train", train),
            ("valid", tokenize_documents(codec, valid)),
        ):
            d = folder / split
            d.mkdir()
            save(d / "tokens.json", data)
            docs = list(data["documents"].values())
            labels = np.concatenate([ids[32:] for ids in docs]).astype("i4")
            np.save(d / "y.npy", labels)
            lengths = np.concatenate([np.arange(len(ids) - 32) for ids in docs])
            np.save(
                d / "ratio.npy",
                np.minimum(lengths[:, None] * RATIO6_SCALE, 0.25).astype("f4"),
            )
            print(split, len(docs), len(labels))
            write_blocks(d / "past.npz", past_blocks(docs, idf, columns["G7-D"]), 1000)
        folder.rename(SHARED)


def paths(out, split):
    d = SHARED / split
    return [out / f"{split}.npz", d / "past.npz", d / "ratio.npy"]


def prepare(name, out):
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text())["case"] != list(CASES[name]):
            raise ValueError("Trial settings changed; use a new ID")
        return
    start = monotonic()
    corpus()
    data = json.loads((SHARED / "train/tokens.json").read_text())
    rank = np.load(SHARED / "ranking.npy")
    freq = np.load(SHARED / "frequency.npy")
    basis, centers = make_basis(
        name, rank, np.load(SHARED / "permutation.npy"), data["bos"], data["eos"]
    )
    sparse.save_npz(out / "basis.npz", basis)
    np.save(out / "centers.npy", centers)
    h = CASES[name][1]
    stats = {
        "case": CASES[name],
        "coverage": float(freq[rank[:h]].sum() / freq.sum()),
        "occupancy": np.bincount(centers, minlength=basis.shape[1]).tolist(),
    }
    for split in ("train", "valid"):
        if split == "valid":
            data = json.loads((SHARED / "valid/tokens.json").read_text())
        docs = list(data["documents"].values())
        collisions = 0

        def blocks(docs):
            nonlocal collisions
            for ids in docs:
                w = np.lib.stride_tricks.sliding_window_view(np.asarray(ids[:-1]), 32)
                c = centers[w]
                order = c.argsort(axis=1)
                sorted_ids = np.take_along_axis(w, order, axis=1)
                sorted_c = centers[sorted_ids]
                collisions += int(
                    ((np.diff(sorted_c) == 0) & (np.diff(sorted_ids) != 0))
                    .any(axis=1)
                    .sum()
                )
                yield recent(w, basis)

        nnz = write_blocks(out / f"{split}.npz", blocks(docs), basis.shape[1])
        x = load_features(paths(out, split))
        y = np.load(SHARED / split / "y.npy")
        assert x.shape == (len(y), basis.shape[1] + 1006)
        ctx = Context(out)
        for i, token in enumerate(docs[0][32:160]):
            assert token == y[i]
            np.testing.assert_allclose(ctx.row(), x[i : i + 1].toarray()[0], atol=1e-6)
            ctx.add(token)
        stats[split] = {
            "rows": len(y),
            "mean_nnz": nnz,
            "collision_rate": collisions / len(y),
        }
        print(split, stats[split])
    stats.update(
        seconds=monotonic() - start,
        input_weights=basis.shape[1] * 1024 + 1006 * 1024,
        bytes_features=sum(
            f.stat().st_size
            for f in [
                *out.glob("*.0.*"),
                *SHARED.glob("*/*.0.*"),
                *SHARED.glob("*/ratio.npy"),
                *SHARED.glob("*/*.npz"),
                *out.glob("*.npz"),
            ]
        ),
    )
    save(out / "config.json", stats)


class Context:
    def __init__(self, out):
        self.basis = sparse.load_npz(out / "basis.npz")
        self.idf = np.load(SHARED / "idf.npy")
        self.columns = np.load(SHARED / "past.npy")
        import sentencepiece as sp

        self.codec = sp.SentencePieceProcessor(
            model_file=str(SHARED / "tokenizer.model")
        )
        self.reset()

    def reset(self):
        self.window = [self.codec.bos_id()] * 32
        self.past = HashHistory(1000, self.idf, self.columns)
        self.n = 0

    def add(self, token):
        old = self.window.pop(0)
        if self.n >= 32:
            self.past.add(old)
        self.window.append(token)
        self.n += 1

    def tail(self):
        hist = self.past.row()
        norm = np.linalg.norm(hist)
        if norm:
            hist /= norm
        return np.r_[hist, np.minimum(self.n * RATIO6_SCALE, 0.25)].astype("f4")

    def row(self):
        return np.r_[
            recent(np.array([self.window]), self.basis).toarray()[0], self.tail()
        ]


def summary(path, row):
    rows = {}
    if path.exists():
        with path.open() as f:
            rows = {r["name"]: r for r in csv.DictReader(f)}
    rows[row["name"]] = row
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerows(rows.values())


def train(name, out):
    import tensorflow as tf
    from libs import model
    from pipelines.common import configure_gpu

    configure_gpu(int(os.getenv("GPU_MIB", "6144")))
    x = load_features(paths(out, "valid"))
    y = np.load(SHARED / "valid/y.npy")
    rank = np.load(SHARED / "ranking.npy")
    prev = np.roll(y, 1)
    prev[0] = prev[-1]  # EOS marks a document boundary and is never a body word

    @tf.function(reduce_retracing=True)
    def score(net, features, labels):
        pred = net(features, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            labels, tf.cast(pred, tf.float32)
        )
        return tf.reduce_sum(loss), tf.argmax(pred, 1, output_type=tf.int32)

    def measure(net, epoch, state, metrics):
        start = monotonic()
        total = 0.0
        correct = np.zeros(len(y), bool)
        for i in range(0, len(y), 2048):
            sl = slice(i, i + 2048)
            loss, ids = score(net, x[sl].toarray(), y[sl])
            total += float(loss)
            correct[sl] = ids.numpy() == y[sl]
        metrics.update(
            val_loss=total / len(y),
            val_accuracy=float(correct.mean()),
            val_ppl=float(np.exp(total / len(y))),
            train_ppl=float(np.exp(metrics["loss"])),
            valid_seconds=monotonic() - start,
            peak_mib=tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20,
        )
        if epoch == 30:
            for label, h in [("rare", 250), ("shared", CASES[name][1])]:
                for pos, arr in [("prev", prev), ("target", y)]:
                    mask = np.isin(arr, rank[h:])
                    metrics[label + "_" + pos + "_n"] = int(mask.sum())
                    metrics[label + "_" + pos + "_acc"] = (
                        float(correct[mask].mean()) if mask.any() else None
                    )
        print("Validation", epoch, metrics)

    meta = out / "metadata.json"
    state = model.train(
        paths(out, "train"),
        SHARED / "train/y.npy",
        SHARED / "tokenizer.model",
        out / "model.keras",
        meta,
        epochs=30,
        resume=meta.exists(),
        hidden_param=[(1024, "relu")] * 2,
        batch_size=4096,
        patience=31,
        learn_options=model.parse_learn_options("Orthogonal"),
        epoch_end=measure,
    )
    hist = state["history"]
    assert len(hist) == 30
    best = max(range(30), key=lambda i: hist[i]["val_accuracy"])
    row = {
        "name": name,
        "best_epoch": best + 1,
        "best_acc": hist[best]["val_accuracy"],
        "seconds_2_30": np.mean([m["train_seconds"] for m in hist[1:]]),
    }
    for epoch in [10, 20, 30]:
        row.update({f"e{epoch}_{k}": v for k, v in hist[epoch - 1].items()})
    summary(ROOT / "training_summary.csv", row)


def repetitions(text):
    words = any(
        re.search("[ぁ-んァ-ヶ一-龥a-zA-Z]", m[1])
        for m in re.finditer(r"([^\s]{2,20}?)\1{2,}", text)
    )
    longest = max(
        (
            len(m[0])
            for m in re.finditer(r"(.)\1*", text)
            if unicodedata.category(m[1])[0] in "PS"
        ),
        default=0,
    )
    return words, longest


def sample(name, out):
    from copy import copy

    import tensorflow as tf
    from experiment_scripts.sampling.run import (
        LIMIT,
        SEED,
        TRIALS,
        distribution,
        evaluate,
    )
    from pipelines.common import configure_gpu

    configure_gpu(1536)
    assert len(json.loads((out / "metadata.json").read_text())["history"]) == 30
    net = tf.keras.models.load_model(out / "model.keras", compile=False)
    net.layers[-1].activation = tf.keras.activations.linear
    predict = tf.function(
        lambda x: net(x, training=False),
        input_signature=[tf.TensorSpec([None, net.input_shape[-1]], tf.float32)],
    )
    base = Context(out)
    contexts = [copy(base) for _ in range(100)]
    for ctx in contexts:
        ctx.reset()
    seq = [[] for _ in contexts]
    rng = [np.random.default_rng([SEED, j]) for j in range(100)]
    active = list(range(100))
    predict(np.stack([base.row()])).numpy()
    start = monotonic()
    for _ in range(LIMIT):
        windows = np.array([contexts[j].window for j in active])
        tails = np.stack([contexts[j].tail() for j in active])
        logits = predict(
            np.hstack([recent(windows, base.basis).toarray(), tails])
        ).numpy()
        pending = []
        for j, z in zip(active, logits):
            ids, weights = distribution(z, seq[j], TRIALS[6])
            token = int(rng[j].choice(ids, p=weights))
            if token != base.codec.eos_id():
                seq[j].append(token)
                contexts[j].add(token)
                pending.append(j)
        active = pending
        if not active:
            break
    elapsed = monotonic() - start
    rows = []
    for ids in seq:
        text = base.codec.decode([base.codec.piece_to_id("<n>"), *ids])[3:].replace(
            "<n>", "\n"
        )
        word, longest = repetitions(text)
        rows.append(
            {
                "tokens": len(ids),
                "eos": len(ids) < LIMIT,
                "text": text,
                "repeat": word,
                "first500": repetitions(text[:500])[0],
                "symbol_max": longest,
            }
        )
    stats = evaluate(rows, "P6")
    stats.update(
        seconds=elapsed,
        tokens_s=stats["tokens"] / elapsed,
        consecutive=sum(r["repeat"] for r in rows),
        first500=sum(r["first500"] for r in rows),
        symbol4=sum(r["symbol_max"] >= 4 for r in rows),
        symbol_max=max(r["symbol_max"] for r in rows),
    )
    folder = out / "P6"
    folder.mkdir(exist_ok=True)
    save(
        folder / "samples.json",
        {
            "seed": SEED,
            "params": TRIALS[6],
            "inference_epoch": 30,
            "checkpoint": "model.keras",
            "samples": rows,
            "metrics": stats,
        },
    )
    (folder / "generated.txt").write_text(
        "\n\n".join(f"SAMPLE{i}: {r['text']}" for i, r in enumerate(rows, 1))
    )
    summary(ROOT / "sampling_summary.csv", dict(name=name, **stats))
    print(stats)


if __name__ == "__main__":
    stages = {"prepare": prepare, "train": train, "sample": sample}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=stages)
    parser.add_argument("name", choices=CASES)
    args = parser.parse_args()
    output = ROOT / args.name
    output.mkdir(parents=True, exist_ok=True)
    stages[args.stage](args.name, output)
