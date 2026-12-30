"""NTP01: rolling 32-token SD+T, paired with the archived recent32 OOF rows."""

import csv
from pathlib import Path
import sqlite3
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "impl_dwbow_chabsa"))
from benchmark import folds, indices, predict, summarize, write_csv
from features import read, save

BASE = ROOT / "impl_dwbow_chabsa/_data/recent32"
OUT = ROOT / "_data/impl_tsf/verifications/ntp/NTP01"
BOS, EOS, FUTURE = 1, 2, 4096
WINDOW, BATCH = 32, 4096


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def restore():
    db = ROOT / "_data/impl_preprocessing/texts.sqlite3"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        keys = [
            k
            for k, t in con.execute(
                "SELECT source_key,normalized FROM texts WHERE source_category='chabsa_data' ORDER BY id"
            )
            if t and t.strip()
        ]
    splits = folds(keys)
    docs = {k: [] for k in keys}
    for fold, split in splits.items():
        order = []
        for r in rows(BASE / fold / "predictions.csv"):
            k = r["document_id"]
            if not docs[k]:
                order.append(k)
            assert len(docs[k]) == int(r["position"])
            docs[k].append(int(r["target_id"]))
        assert order == split["test"]
    assert len(docs) == 230 and sum(map(len, docs.values())) == 198923
    offsets = {}
    start = 0
    for k, ids in docs.items():
        assert (
            ids[-1] == EOS
            and EOS not in ids[:-1]
            and BOS not in ids
            and 0 <= min(ids) <= max(ids) < FUTURE
        )
        offsets[k] = (start, start + len(ids))
        start += len(ids)
    return splits, offsets, np.concatenate(list(docs.values())).astype(np.int32)


def basis(train_ids, n_docs):
    freq = np.bincount(train_ids, minlength=FUTURE + 1)
    freq[BOS] = n_docs
    assert freq[EOS] == n_docs and freq[FUTURE] == 0
    i = np.arange(len(freq))
    z = 1 - (2 * i + 1) / len(i)
    r = np.sqrt(1 - z * z)
    angle = np.pi * (3 - np.sqrt(5)) * i
    points = np.column_stack((r * np.cos(angle), r * np.sin(angle), z))
    return (
        np.random.default_rng(42).permutation(points)
        * np.cbrt((freq + 1) / (freq.max() + 1))[:, None]
    )


def encode(ids, table):
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(ids, (WINDOW, 0), constant_values=BOS), WINDOW
    )[:-1]
    x = table[
        np.pad(history, ((0, 0), (2, 2)), constant_values=((0, 0), (BOS, FUTURE)))
    ]
    l = (x[:, :-4] + 2 * x[:, 1:-3]) / 3
    r = (2 * x[:, 3:-1] + x[:, 4:]) / 3
    return (
        np.concatenate((x[:, 2:-2], (l + r) / 2, (r - l) / 2), axis=2)
        .reshape(len(ids), 288)
        .astype(np.float16)
    )


def trial(fold, split, offsets, y):
    from tensorflow import keras

    folder = OUT / fold
    folder.mkdir(exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    parts = {k: indices(v, offsets) for k, v in split.items()}
    table = basis(y[parts["train"]], len(split["train"]))
    np.save(folder / "tbe.npy", table)
    x = np.empty((len(y), 288), np.float16)
    for a, b in offsets.values():
        x[a:b] = encode(y[a:b], table)

    class Dataset(keras.utils.PyDataset):
        def __init__(self, name):
            super().__init__(max_queue_size=2)
            self.name = name
            self.epoch = -1
            self.on_epoch_end()

        def __len__(self):
            return (len(self.order) + BATCH - 1) // BATCH

        def on_epoch_end(self):
            self.epoch += 1
            self.order = parts[self.name]
            if self.name == "train":
                self.order = np.random.default_rng(self.epoch).permutation(self.order)

        def __getitem__(self, i):
            idx = self.order[i * BATCH : (i + 1) * BATCH]
            return x[idx], y[idx]

    if not (folder / "validation.json").exists():
        model = keras.Sequential(
            [
                keras.Input((288,)),
                keras.layers.Dense(
                    256, activation="relu", kernel_initializer="orthogonal"
                ),
                keras.layers.Dense(
                    256, activation="relu", kernel_initializer="orthogonal"
                ),
                keras.layers.Dense(FUTURE),
                keras.layers.Activation("softmax", dtype="float32"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb = keras.callbacks
        hist = model.fit(
            Dataset("train"),
            validation_data=Dataset("val"),
            shuffle=False,
            epochs=1000,
            verbose=0,
            callbacks=[
                cb.TerminateOnNaN(),
                cb.CSVLogger(str(folder / "history.csv")),
                cb.ModelCheckpoint(
                    str(folder / "best.keras"), monitor="val_loss", save_best_only=True
                ),
                cb.EarlyStopping(monitor="val_loss", patience=20, min_delta=1e-4),
            ],
        )
        loss = hist.history["val_loss"]
        assert np.isfinite(loss).all()
        save(
            folder / "validation.json",
            dict(best_epoch=int(np.argmin(loss)) + 1, epochs=len(loss), loss=min(loss)),
        )
    model = keras.models.load_model(folder / "best.keras", compile=False)
    write_csv(
        folder / "predictions.csv",
        predict(model, Dataset("test"), split["test"], offsets),
    )
    stats = {
        r["group"]: r
        for r in summarize(rows(folder / "predictions.csv"))
        if r["group"] in ("main", "all")
    }
    save(folder / "metrics.json", stats)
    print(fold, stats["main"], flush=True)


def main():
    splits, offsets, y = restore()
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "folds.json", splits)
    save(OUT / "offsets.json", offsets)
    np.save(OUT / "targets.npy", y)
    import tensorflow as tf

    tf.keras.mixed_precision.set_global_policy(
        "mixed_float16" if tf.config.list_physical_devices("GPU") else "float32"
    )
    save(
        OUT / "config.json",
        dict(
            tensorflow=tf.__version__,
            policy=tf.keras.mixed_precision.global_policy().name,
            seed=42,
            batch=BATCH,
            window=WINDOW,
        ),
    )
    for fold, split in splits.items():
        trial(fold, split, offsets, y)


if __name__ == "__main__":
    main()
