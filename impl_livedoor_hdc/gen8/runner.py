"""Matched livedoor runs with independent learned DWBoW projections."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from experiment_scripts.sampling.run import LIMIT, SEED, TRIALS, distribution, evaluate
from libs.features.gen4 import RATIO6_SCALE
from libs.features.gen7 import prepare_corpus
from libs.tokenize_text import WINDOW, tokenize_documents


def features(tokens, positions, lengths, vocab, bos, ratio):
    """positions points at the target. lengths excludes the BOS prefix."""
    batch = tf.size(positions)

    def accumulate(rows, ids, weights):
        return tf.scatter_nd(tf.stack([rows, ids], axis=-1), weights, [batch, vocab])

    d = tf.range(1, WINDOW + 1)
    ids = tf.gather(tokens, tf.maximum(positions[:, None] - d, 0))
    ids = tf.where(d <= lengths[:, None], ids, bos)
    recent = accumulate(tf.broadcast_to(tf.range(batch)[:, None], tf.shape(ids)),
                        ids, tf.broadcast_to(1 / tf.cast(d, tf.float32), tf.shape(ids)))
    offsets = tf.ragged.range(tf.maximum(lengths - WINDOW, 0))
    rows = tf.cast(offsets.value_rowids(), tf.int32)
    x = offsets.flat_values
    ids = tf.gather(tokens, tf.gather(positions, rows) - WINDOW - 1 - x)
    weights = .02 + .98 / tf.square(1 + tf.cast(x, tf.float32) / 32)
    past = .5 * tf.math.log1p(accumulate(rows, ids, weights))
    inputs = [recent, past]
    if ratio:
        inputs.append(tf.minimum(tf.cast(lengths[:, None], tf.float32) * RATIO6_SCALE, .25))
    return inputs


def build(vocab, ratio):
    inputs = [keras.Input((vocab,), name=name) for name in ("recent", "past")]
    branches = [keras.layers.Dense(2048, activation="relu", name=name)(x)
                for name, x in zip(("dwbow32", "dwbow_all"), inputs)]
    if ratio:
        inputs.append(keras.Input((6,), name="ratio6"))
        branches.append(inputs[-1])
    x = keras.layers.Concatenate()(branches)
    for _ in range(2):
        x = keras.layers.Dense(1024, activation="relu")(x)
    logits = keras.layers.Dense(vocab)(x)
    model = keras.Model(inputs, keras.layers.Activation("linear", dtype="float32")(logits))
    return model


def dataset(data, batch, shuffle):
    docs = [ids[WINDOW:] for ids in data["documents"].values()]
    tokens = tf.constant(np.concatenate(docs), tf.int32)
    lengths = tf.constant(np.concatenate([np.arange(len(doc)) for doc in docs]), tf.int32)
    n = len(tokens)
    ds = tf.data.Dataset.range(n, output_type=tf.int32)
    if shuffle:
        ds = ds.shuffle(n, seed=42)

    def lookup(pos):
        return (pos, tf.gather(lengths, pos)), tf.gather(tokens, pos)

    return ds.batch(batch).map(lookup).prefetch(1), tokens


def train(model, data, ratio, batch, epochs, folder):
    train_ds, train_ids = dataset(data[0], batch, True)
    valid_ds, valid_ids = dataset(data[1], batch, False)

    # Expand only the current batch on device, keeping the corpus as integer IDs.
    class TrainingModel(keras.Model):
        def call(self, inputs, training=False):
            pos, lengths = inputs
            xs = features(train_ids if training else valid_ids, pos, lengths,
                          data[0]["vocab"], data[0]["bos"], ratio)
            return self.network(xs, training=training)

    wrapper = TrainingModel()
    wrapper.network = model
    wrapper.compile(keras.optimizers.Adam(.001),
                    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    metrics=["accuracy"], jit_compile=False)

    class SaveBest(keras.callbacks.Callback):
        best = np.inf

        def on_epoch_begin(self, epoch, logs=None):
            self.start = time.monotonic()

        def on_epoch_end(self, epoch, logs=None):
            logs["seconds"] = time.monotonic() - self.start
            if not np.isfinite(logs["val_loss"]):
                raise ValueError("Non-finite validation loss")
            if logs["val_loss"] < self.best:
                self.best = logs["val_loss"]
                model.save_weights(folder / "best.weights.h5")

    wrapper.fit(train_ds, validation_data=valid_ds, epochs=epochs, verbose=2, shuffle=False,
                callbacks=[SaveBest(), keras.callbacks.CSVLogger(folder / "history.csv")])
    model.load_weights(folder / "best.weights.h5")


def sample(model, codec, ratio, count, limit):
    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32)])
    def predict(history):
        n = tf.shape(history)[1]
        pos = tf.range(1, tf.shape(history)[0] + 1) * n
        # A spare element permits safe gathering even for empty prompts.
        tokens = tf.concat([tf.reshape(history, [-1]), [codec.bos_id()]], 0)
        xs = features(tokens, pos, tf.fill(tf.shape(pos), n), len(codec), codec.bos_id(), ratio)
        return model(xs, training=False)

    histories = [[] for _ in range(count)]
    rng = [np.random.default_rng([SEED, i]) for i in range(count)]
    active = list(range(count))
    for _ in range(limit):
        logits = predict(tf.constant([histories[i] for i in active], tf.int32)).numpy()
        remaining = []
        for i, z in zip(active, logits):
            z[codec.bos_id()] = -np.inf
            ids, probs = distribution(z, histories[i], TRIALS[6])
            token = int(rng[i].choice(ids, p=probs))
            if token != codec.eos_id():
                histories[i].append(token)
                remaining.append(i)
        active = remaining
        if not active:
            break
    return [dict(tokens=len(h), eos=i not in active, text=codec.decode(h).replace("<n>", "\n"))
            for i, h in enumerate(histories)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--db", type=Path, default=Path("_data/impl_preprocessing/texts.sqlite3"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.out or Path("_ex_data/impl_livedoor_hdc") / ("gen8-smoke" if args.smoke else "gen8")
    root.mkdir(parents=True, exist_ok=False)
    codec, training, valid, _, _ = prepare_corpus(args.db, root)
    validation = tokenize_documents(codec, valid)
    if args.smoke:
        for data in (training, validation):
            data["documents"] = dict(list(data["documents"].items())[:4])
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    summary = []
    for ratio in (False, True):
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        folder = root / ("G8-RATIO6" if ratio else "G8-BASE")
        folder.mkdir()
        model = build(len(codec), ratio)
        print(folder, model.count_params())
        train(model, (training, validation), ratio, 1024,
              1 if args.smoke else 30, folder)
        rows = sample(model, codec, ratio, 2 if args.smoke else 100, 4 if args.smoke else LIMIT)
        (folder / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        summary.append(evaluate(rows, folder.name))
        print(summary[-1])
        (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
