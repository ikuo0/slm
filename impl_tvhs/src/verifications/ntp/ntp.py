"""TVHS: recent32 shared Hash-DWBoW with or without the NTP01 sequence."""

import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from impl_tsf.src.verifications.ntp import ntp as tsf

OUT = ROOT / "_data/impl_tvhs/verifications/ntp"
BINS = 2048
WINDOW = tsf.WINDOW
BATCH = tsf.BATCH
WIDTHS = {"TVHS01": BINS, "TVHS02": WINDOW * 9 + BINS}
DISTANCE_WEIGHTS = 1.0 / np.arange(WINDOW, 0, -1)


def hash_dwbow(ids):
    """One shared vector per target. Accumulate repeats and collisions before rounding."""
    padded = np.pad(ids, (WINDOW, 0), constant_values=tsf.BOS)
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[:-1]
    out = np.zeros((len(ids), BINS), np.float32)
    np.add.at(out, (np.arange(len(ids))[:, None], windows % BINS), DISTANCE_WEIGHTS)
    return out.astype(np.float16)


def encode(ids, table=None):
    hashed = hash_dwbow(ids)
    if table is None:
        return hashed
    return np.concatenate((tsf.encode(ids, table), hashed), axis=1)


def trial(folder, method, split, offsets, y, epochs=1000):
    from tensorflow import keras

    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "metrics.json").exists():
        return
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    parts = {k: tsf.indices(v, offsets) for k, v in split.items()}
    table = None
    if method == "TVHS02":
        table = tsf.basis(y[parts["train"]], len(split["train"]))
        np.save(folder / "tbe.npy", table)
    x = np.empty((len(y), WIDTHS[method]), np.float16)
    for a, b in offsets.values():
        x[a:b] = encode(y[a:b], table)
    print(method, folder.name, x.shape, flush=True)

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
                keras.Input((WIDTHS[method],)),
                keras.layers.Dense(
                    256, activation="relu", kernel_initializer="orthogonal"
                ),
                keras.layers.Dense(
                    256, activation="relu", kernel_initializer="orthogonal"
                ),
                keras.layers.Dense(tsf.FUTURE),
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
            epochs=epochs,
            verbose=2,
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
        tsf.save(
            folder / "validation.json",
            dict(best_epoch=int(np.argmin(loss)) + 1, epochs=len(loss), loss=min(loss)),
        )
    model = keras.models.load_model(folder / "best.keras", compile=False)
    tsf.write_csv(
        folder / "predictions.csv",
        tsf.predict(model, Dataset("test"), split["test"], offsets),
    )
    stats = {
        r["group"]: r
        for r in tsf.summarize(tsf.rows(folder / "predictions.csv"))
        if r["group"] in ("main", "all")
    }
    tsf.save(folder / "metrics.json", stats)
    print(folder.name, stats["main"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=WIDTHS)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    splits, offsets, y = tsf.restore()
    import tensorflow as tf

    tf.keras.mixed_precision.set_global_policy(
        "mixed_float16" if tf.config.list_physical_devices("GPU") else "float32"
    )
    for method in ([args.method] if args.method else WIDTHS):
        dest = OUT / method
        dest.mkdir(parents=True, exist_ok=True)
        config = dict(
            method=method,
            width=WIDTHS[method],
            bins=BINS,
            window=WINDOW,
            batch=BATCH,
            seed=42,
            tensorflow=tf.__version__,
            policy=tf.keras.mixed_precision.global_policy().name,
        )
        for filename, data in [
            ("folds.json", splits),
            ("offsets.json", {k: list(v) for k, v in offsets.items()}),
            ("config.json", config),
        ]:
            path = dest / filename
            if path.exists() and tsf.read(path) != data:
                raise ValueError(f"Cannot resume with changed {path}")
            tsf.save(path, data)
        target = dest / "targets.npy"
        if target.exists():
            np.testing.assert_array_equal(np.load(target), y)
        else:
            np.save(target, y)
        for fold, split in splits.items():
            if args.fold is None or fold == f"fold_{args.fold:02}":
                trial(dest / fold, method, split, offsets, y)


if __name__ == "__main__":
    main()
