"""chABSA DWBoW baseline. Run stages separately to reuse the arrays."""
import argparse
import math
from pathlib import Path

import numpy as np

from features import prepare, read, save

ROOT = Path(__file__).resolve().parent
PARTS = {"both": ("recent", "history"), "recent": ("recent",), "history": ("history",)}


def components(meta, mode):
    if mode == "dwbowtos":
        return [(key, meta["widths"][key]) for key in meta.get("parts", ("recent", "history", "tos"))]
    if mode == "bowtad":
        return [(key, meta["widths"][key]) for key in ("bow", "tad")]
    return [(part, meta["vocab"]) for part in PARTS[mode]]


def batches(keras, root, name, mode, batch, meta, indices=None):
    class Dataset(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(max_queue_size=2)
            part_name = "all" if indices is not None else name
            folder = root / part_name
            parts = components(meta, mode)
            self.x = [np.load(folder / (part + ".npy"), mmap_mode="r")
                      for part, _ in parts]
            self.y = np.load(folder / "targets.npy", mmap_mode="r")
            n = meta["splits"][part_name]["samples"]
            if self.y.shape != (n,) or any(
                a.shape != (n, width) for a, (_, width) in zip(self.x, parts)
            ):
                raise ValueError(f"{name}: 配列サイズが metadata.json と一致しません")
            self.epoch = 0
            self.order = indices
            self.permute()

        def permute(self):
            if name == "train":
                self.order = np.random.default_rng(self.epoch).permutation(
                    len(self.y) if indices is None else indices)

        def on_epoch_end(self):
            self.epoch += 1
            self.permute()

        def __len__(self):
            return math.ceil((len(self.y) if self.order is None else len(self.order)) / batch)

        def __getitem__(self, index):
            rows = slice(index * batch, (index + 1) * batch)
            if self.order is not None:
                rows = self.order[rows]
            return np.concatenate([a[rows] for a in self.x], axis=1), self.y[rows]

    return Dataset()


def train(args, *, fold=None, indices=None, hidden=256):
    import tensorflow as tf
    from tensorflow import keras

    meta = read(args.data / "metadata.json")
    args.run.mkdir(parents=True, exist_ok=False)
    keras.backend.clear_session()
    indices = indices or {}
    keras.utils.set_random_seed(42)
    mixed = bool(tf.config.list_physical_devices("GPU"))
    keras.mixed_precision.set_global_policy("mixed_float16" if mixed else "float32")
    width = sum(size for _, size in components(meta, args.mode))
    model = keras.Sequential([
        keras.Input((width,)),
        keras.layers.Dense(hidden, activation="relu", kernel_initializer="orthogonal"),
        keras.layers.Dense(hidden, activation="relu", kernel_initializer="orthogonal"),
        keras.layers.Dense(meta["vocab"]),
        keras.layers.Activation("softmax", dtype="float32"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    config = dict(mode=args.mode, hidden=hidden, batch=args.batch, epochs=args.epochs, seed=42,
                  mixed=mixed, data=str(args.data.resolve()), tensorflow=tf.__version__)
    config["fold"] = fold
    save(args.run / "config.json", config)
    history = model.fit(
        batches(keras, args.data, "train", args.mode, args.batch, meta, indices.get("train")),
        validation_data=batches(keras, args.data, "val", args.mode, args.batch, meta, indices.get("val")),
        shuffle=False, epochs=args.epochs, verbose=2,
        callbacks=[
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.CSVLogger(str(args.run / "history.csv")),
            keras.callbacks.ModelCheckpoint(str(args.run / "best.keras"),
                                            monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, min_delta=1e-4),
        ],
    )
    loss = history.history["val_loss"]
    best = int(np.argmin(loss))
    save(args.run / "validation.json", dict(
        best_epoch=best + 1, epochs=len(loss), loss=float(loss[best]),
        accuracy=float(history.history["val_accuracy"][best]),
        perplexity=math.exp(loss[best]),
    ))


def evaluate(run):
    from tensorflow import keras

    config = read(run / "config.json")
    root = Path(config["data"])
    meta = read(root / "metadata.json")
    data = batches(keras, root, "test", config["mode"], config["batch"], meta)
    model = keras.models.load_model(run / "best.keras", compile=False)
    model.compile(loss="sparse_categorical_crossentropy",
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                           keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5")])
    scores = {k: float(v) for k, v in model.evaluate(data, return_dict=True, verbose=0).items()}
    scores.update(perplexity=math.exp(scores["loss"]), samples=len(data.y))
    save(run / "test.json", scores)
    print(scores)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "evaluate"):
        p = commands.add_parser(stage)
        if stage != "evaluate":
            p.add_argument("--data", type=Path, default=ROOT / "_data/features")
        if stage != "prepare":
            p.add_argument("--run", type=Path, default=ROOT / "_data/baseline")
        if stage == "prepare":
            p.add_argument("--db", type=Path,
                           default=ROOT.parent / "_data/impl_preprocessing/texts.sqlite3")
            p.add_argument("--shared", type=Path)
            p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
        if stage == "train":
            p.add_argument("--epochs", type=int, default=1000)
            p.add_argument("--batch", type=int, default=4096)
            p.add_argument("--mode", choices=PARTS, default="both")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.db, args.data, args.shared, args.dtype)
    elif args.stage == "train":
        if min(args.batch, args.epochs) < 1:
            parser.error("--batch と --epochs は正整数を指定してください")
        train(args)
    else:
        evaluate(args.run)


if __name__ == "__main__":
    main()
