"""第5世代専用。分割・訓練・選択・最終テストを順に実行する。"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time

import numpy as np
from scipy import sparse
import sentencepiece as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))
from libs import features, model, tokenize_text

OUT = ROOT / "_data"
SHARED = OUT / "shared"
DB = ROOT.parents[1] / "_data/impl_preprocessing/texts.sqlite3"
SP = SHARED / "tokenizer.model"
BATCH = 4096


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def documents():
    with sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT source_key, normalized FROM texts "
                          "WHERE source_category='chabsa_data' ORDER BY id")
        return {k: v.strip() for k, v in rows if v.strip()}


def encode(name):
    folder = SHARED / name
    folder.mkdir(exist_ok=True)
    codec = sp.SentencePieceProcessor(model_file=str(SP))
    docs = documents()
    keys = read(SHARED / "split.json")[name]
    tokens = {k: tokenize_text.encode_context(codec, docs[k]) + [codec.eos_id()] for k in keys}
    save(folder / "tokens.json", dict(vocab=len(codec), bos=codec.bos_id(),
                                      eos=codec.eos_id(), documents=tokens))
    stats = features.run(folder / "tokens.json", folder / "x.npz", folder / "y.npy",
                         folder / "basis.npz", weight="inverse", seed=42, hdc_dim=0)
    count = sum(len(ids)-33 for ids in tokens.values())
    unknown = sum(ids.count(codec.unk_id()) for ids in tokens.values())
    stats.update(documents=len(keys), vocab=len(codec), text_tokens=count,
                 unknown=unknown, unknown_rate=unknown/count)
    print(name, stats)
    save(folder / "metadata.json", stats)


def prepare():
    docs = documents()
    assert len(docs) == len(set(docs.values())) == 230
    assert len({k.split("-")[1] for k in docs}) == len(docs)
    keys = np.random.default_rng(42).permutation(list(docs)).tolist()
    SHARED.mkdir(parents=True)
    save(SHARED / "split.json", dict(train=keys[:184], val=keys[184:207], test=keys[207:]))
    # 既存の語彙学習処理に訓練文書だけを渡す。
    db_path = SHARED / "train.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE texts(id INTEGER PRIMARY KEY,source_key,normalized,source_category)")
        db.executemany("INSERT INTO texts(source_key,normalized,source_category) VALUES(?,?,'chabsa_data')",
                       [(k, docs[k]) for k in keys[:184]])
    tokenize_text.run(db_path, SHARED / "tokens.json", SP, 4096)
    for name in ("train", "val"):
        encode(name)
    assert read(SHARED / "tokens.json") == read(SHARED / "train/tokens.json")


def arrays(name):
    folder = SHARED / name
    return sparse.load_npz(folder / "x.npz"), np.load(folder / "y.npy")


def evaluate(net, inputs):
    metrics = model._evaluate_initial(net, *inputs, BATCH)
    metrics["perplexity"] = math.exp(metrics["loss"])
    return metrics


def fit(case):
    import tensorflow as tf
    from tensorflow import keras
    folder = OUT / case / "SR2000"
    folder.mkdir(parents=True, exist_ok=True)
    latest, meta = folder / "latest.keras", folder / "metadata.json"
    best = folder / "model.keras"
    x, y = arrays("train")
    val = arrays("val")
    gpu = bool(tf.config.list_logical_devices("GPU"))
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    t = time.monotonic()
    if meta.exists():
        state = read(meta)
        net = keras.models.load_model(latest)
        assert state["updates"] == int(net.optimizer.iterations.numpy())
        t -= state["history"][-1]["elapsed"]
    else:
        layers = [keras.Input((x.shape[1],))]
        for _ in range(2):
            layers.append(keras.layers.Dense(256, activation="relu", kernel_initializer="orthogonal"))
        layers.append(keras.layers.Dense(x.shape[1], activation="softmax"))
        net = keras.Sequential(layers)
        adam = keras.optimizers.Adam() if case in "AB" else keras.optimizers.Adam(beta_2=0.99)
        net.compile(adam, "sparse_categorical_crossentropy", metrics=["accuracy"])
        if gpu:
            net = model._mixed_model(net)
        state = dict(case=case, mixed=gpu, beta2=adam.beta_2, history=[],
                     initial=evaluate(net, val), best_epoch=0, early_wait=0)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", min_delta=0.0001, patience=20)
    reduce = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5,
                                               min_lr=1e-6) if case in "BD" else None
    callbacks = [stop] if reduce is None else [reduce, stop]
    for cb in callbacks:
        cb.set_model(net)
        cb.on_train_begin()
    for k, cb in (("early", stop), ("reduce", reduce)):
        if cb and k+"_best" in state:
            cb.best, cb.wait = state[k+"_best"], state[k+"_wait"]
    if reduce:
        reduce.cooldown_counter = state.get("cooldown", 0)
    step = tf.function(net.train_step, jit_compile=gpu, reduce_retracing=True)
    for i in range(len(state["history"]), 1000):
        if stop.wait >= 20:
            break
        lr = float(net.optimizer.learning_rate.numpy())
        order = np.random.default_rng(i).permutation(len(y))
        if gpu:
            metrics = model._gpu_epoch(net, step, x, y, order, BATCH)
        else:
            net.reset_metrics()
            for start in range(0, len(y), BATCH):
                ids = order[start:start+BATCH]
                logs = step((x[ids].toarray(), y[ids]))
            metrics = {k: float(v.numpy()) for k,v in logs.items()}
        v = evaluate(net, val)
        metrics.update(val_loss=v["loss"], val_accuracy=v["accuracy"],
                       val_perplexity=v["perplexity"], epoch=i+1, lr=lr)
        for cb in callbacks:
            cb.on_epoch_end(i, dict(metrics))
        metrics.update(next_lr=float(net.optimizer.learning_rate.numpy()), elapsed=time.monotonic()-t)
        if v["loss"] < state.get("best_loss", math.inf):
            state.update(best_loss=v["loss"], best_epoch=i+1)
            net.save(folder / "new.keras")
            (folder / "new.keras").replace(best)
        state["history"].append(metrics)
        state.update(early_best=float(stop.best), early_wait=stop.wait,
                     updates=int(net.optimizer.iterations.numpy()))
        if reduce:
            state.update(reduce_best=float(reduce.best), reduce_wait=reduce.wait,
                         cooldown=reduce.cooldown_counter)
        print(case, i+1, metrics, flush=True)
        model._save_checkpoint(net, latest, meta, state)
    net = keras.models.load_model(best)
    scores = {name:evaluate(net, inputs) for name,inputs in [('train',(x,y)),('val',val)]}
    assert abs(scores["val"]["loss"] - state["best_loss"]) < 1e-5
    save(folder / "scores.json", scores)
    print(case, state["best_epoch"], scores, flush=True)
    with (folder / 'history.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=state['history'][0])
        w.writeheader()
        w.writerows(state['history'])


def generate(case):
    folder = OUT / case / "SR8100"
    folder.mkdir(exist_ok=True)
    output = folder / "generated.txt"
    stats = model.generate(OUT / case / "SR2000/model.keras", SP,
                           SHARED / "train/basis.npz", output, "",
                           num_sample=10, prob_power=1.0, seed=20261222)
    texts = re.split(r"^SAMPLE ?\d+(?:\(no eos\))?: ", output.read_text(), flags=re.M)[1:]
    assert len(texts) == len(stats["samples"]) == 10
    codec = sp.SentencePieceProcessor(model_file=str(SP))
    assert tokenize_text.encode_context(codec, "") == [codec.bos_id()] * 32
    train = {codec.decode(ids[32:-1]).replace("<n>", "\n").strip()
             for ids in read(SHARED / "train/tokens.json")["documents"].values()}
    for text, sample in zip(texts, stats["samples"]):
        text = text.strip()
        sample["exact"] = text in train
        sample["prefix_only"] = bool(text and text not in train and
                                     any(v.startswith(text) for v in train))
    save(folder / "metadata.json", stats)


def select():
    rows = []
    for case in "ABCD":
        folder = OUT / case / "SR2000"
        state = read(folder / "metadata.json")
        scores = read(folder / "scores.json")
        train, val = scores["train"], scores["val"]
        h = state["history"]
        best = min(h, key=lambda m: m["val_loss"])
        assert best["epoch"] == state["best_epoch"]
        assert len(h) == 1000 or state["early_wait"] == 20
        changes = [m["epoch"] for m in h if m["lr"] != m["next_lr"]]
        samples = read(OUT / case / "SR8100/metadata.json")["samples"]
        rows.append(dict(case=case, best_epoch=best["epoch"], best_s=best["elapsed"],
                         epochs=len(h), total_s=h[-1]["elapsed"], train_loss=train["loss"],
                         train_acc=train["accuracy"], val_loss=val["loss"],
                         val_acc=val["accuracy"], val_ppl=val["perplexity"],
                         acc_gap=train["accuracy"]-val["accuracy"],
                         loss_gap=val["loss"]-train["loss"], reductions=changes,
                         eos=sum(m["stop_reason"]=="eos" for m in samples),
                         avg_tokens=sum(m["generated_tokens"] for m in samples)/10,
                         exact=sum(m["exact"] for m in samples),
                         prefix_only=sum(m["prefix_only"] for m in samples)))
    with (OUT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # 同じ最小値なら表の順序（標準 Adam 優先）で選ぶ。
    chosen = min(rows, key=lambda row: row["val_loss"])
    save(OUT / "selection.json", chosen)
    print(chosen)


def test_selected():
    from tensorflow import keras
    result = OUT / "test.json"
    if result.exists():
        raise FileExistsError("最終テスト済み")
    chosen = read(OUT / "selection.json")["case"]
    encode("test")
    net = keras.models.load_model(OUT / chosen / "SR2000/model.keras")
    scores = evaluate(net, arrays("test"))
    save(result, dict(case=chosen, **scores))
    print(chosen, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "fit", "generate", "select", "test"])
    parser.add_argument("case", nargs="?", choices=list("ABCD"))
    args = parser.parse_args()
    if args.action in ("fit", "generate"):
        if not args.case:
            parser.error("A〜D を1つ選んでください")
        (fit if args.action == "fit" else generate)(args.case)
    else:
        {"prepare": prepare, "select": select, "test": test_selected}[args.action]()
