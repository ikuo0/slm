"""Matched livedoor runs with frozen autoencoders or Gather."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from experiment_scripts.sampling.run import LIMIT, SEED, TRIALS, distribution, evaluate
from libs.features.gen4 import RATIO6_SCALE
from libs.features.gen7 import prepare_corpus
from pipelines.common import configure_gpu
from libs.tokenize_text import WINDOW, tokenize_documents


def features(tokens, positions, lengths, vocab, bos, ratio):
    """positions points at the target. lengths excludes the BOS prefix."""
    batch = tf.size(positions)

    # Flatten (article position, input column) to merge duplicate tokens.
    width = 2 * vocab + 6 * int(ratio)
    d = tf.range(1, WINDOW + 1)
    ids = tf.gather(tokens, tf.maximum(positions[:, None] - d, 0))
    ids = tf.where(d <= lengths[:, None], ids, bos)
    keys = tf.reshape(tf.range(batch)[:, None] * width + ids, [-1])
    values = tf.tile(1 / tf.cast(d, tf.float32), [batch])

    offsets = tf.ragged.range(tf.maximum(lengths - WINDOW, 0))
    rows = tf.cast(offsets.value_rowids(), tf.int32)
    x = offsets.flat_values
    ids = tf.gather(tokens, tf.gather(positions, rows) - WINDOW - 1 - x)
    weights = .02 + .98 / tf.square(1 + tf.cast(x, tf.float32) / 32)
    keys = tf.concat([keys, rows * width + vocab + ids], 0)
    keys, group = tf.unique(keys)
    values = tf.math.unsorted_segment_sum(tf.concat([values, weights], 0), group, tf.size(keys))
    values = tf.where(keys % width >= vocab, .5 * tf.math.log1p(values), values)
    if ratio:
        extra = tf.range(batch)[:, None] * width + 2 * vocab + tf.range(6)
        ratios = tf.minimum(tf.cast(lengths[:, None], tf.float32) * RATIO6_SCALE, .25)
        keys = tf.concat([keys, tf.reshape(extra, [-1])], 0)
        values = tf.concat([values, tf.reshape(ratios, [-1])], 0)
    return keys // width, keys % width, values, lengths


# Fixed blocks bound temporary memory even for long articles. Padding the
# sparse list before XLA also avoids compiling a new graph for each nnz.
BLOCK = 8192


def blocked(xs):
    rows, cols, values, lengths = xs
    count = tf.size(values)
    bucket = tf.maximum(BLOCK, tf.cast(2. ** tf.math.ceil(
        tf.math.log(tf.cast(count, tf.float32)) / tf.math.log(2.)), tf.int32))
    pad = [[0, bucket - count]]
    # Keras uses the leading input to weight each batch's loss by its size.
    # Repeat real indices for padding to avoid atomics all targeting row 0.
    index = tf.range(bucket) % count
    return (lengths, tf.reshape(tf.gather(rows, index), [-1, BLOCK]),
            tf.reshape(tf.gather(cols, index), [-1, BLOCK]),
            tf.reshape(tf.pad(values, pad), [-1, BLOCK]))


def weighted_sum(table, src, dst, weights, size):
    def add(i, total):
        part = tf.gather(table, src[i]) * weights[i, :, None]
        return i + 1, tf.tensor_scatter_nd_add(total, dst[i, :, None], part)

    initial = tf.zeros([size, tf.shape(table)[1]], table.dtype)
    return tf.while_loop(lambda i, _: i < tf.shape(src)[0], add, (0, initial),
                         parallel_iterations=1)[1]


def gather_dense(kernel, xs):
    lengths, rows, cols, values = xs

    @tf.custom_gradient
    def project(table):
        # Accumulate in FP32. The transpose uses the same bounded operation;
        # no per-token activation needs to survive until backpropagation.
        result = weighted_sum(table, cols, rows, values, tf.size(lengths))

        def grad(dy):
            return weighted_sum(dy, rows, cols, values, tf.shape(table)[0])

        return result, grad

    return project(tf.convert_to_tensor(kernel))


class GatherDense(keras.layers.Layer):
    def __init__(self, width):
        super().__init__(dtype="float32", name="gather_dense")
        self.kernel = self.add_weight(name="kernel", shape=(width, 1024),
                                      initializer="glorot_uniform")
        self.bias = self.add_weight(name="bias", shape=(1024,), initializer="zeros")

    def call(self, xs):
        return tf.nn.relu(gather_dense(self.kernel, xs) + self.bias)


def build(vocab, ratio):
    inputs = [keras.Input((BLOCK,), dtype=dtype) for dtype in ("int32", "int32", "float32")]
    inputs.insert(0, keras.Input((), dtype="int32"))
    x = GatherDense(2 * vocab + 6 * int(ratio))(inputs)
    x = keras.layers.Dense(1024, activation="relu")(x)
    logits = keras.layers.Dense(vocab)(x)
    return keras.Model(inputs, keras.layers.Activation("linear", dtype="float32")(logits))


def dataset(data, batch, shuffle, prefetch=True):
    docs = [ids[WINDOW:] for ids in data["documents"].values()]
    tokens = tf.constant(np.concatenate(docs), tf.int32)
    lengths = tf.constant(np.concatenate([np.arange(len(doc)) for doc in docs]), tf.int32)
    n = len(tokens)
    ds = tf.data.Dataset.range(n, output_type=tf.int32)
    if shuffle:
        ds = ds.shuffle(n, seed=42)

    def lookup(pos):
        return (pos, tf.gather(lengths, pos)), tf.gather(tokens, pos)

    ds = ds.batch(batch).map(lookup)
    if not prefetch:
        return ds, tokens
    if tf.config.list_physical_devices("GPU"):
        ds = ds.apply(tf.data.experimental.prefetch_to_device("/GPU:0", buffer_size=1))
    else:
        ds = ds.prefetch(1)
    return ds, tokens


LATENT = 2048
TRIALS_G8 = (
    ("G8-AE-RATIO6", True, True),
    ("G8-AE-BASE", True, False),
    ("G8-GATHER-RATIO6", False, True),
    ("G8-GATHER-BASE", False, False),
)


def dense_context(xs, vocab, branch):
    rows, cols, values, lengths = xs
    keep = (cols // vocab) == branch
    indices = tf.boolean_mask(tf.stack([rows, cols % vocab], 1), keep)
    return tf.scatter_nd(indices, tf.boolean_mask(values, keep), [tf.size(lengths), vocab])


def encoder(vocab):
    return keras.Sequential([keras.Input((vocab,)), keras.layers.Dense(LATENT, activation="relu")])


def pretrain(data, folder, batch, epochs, only=None):
    # Train one autoencoder at a time. Only training articles enter this stage.
    for branch, name in enumerate(("recent", "past")):
        if only is not None and name != only:
            continue
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        ds, tokens = dataset(data, batch, True, prefetch=False)

        def reconstruct(inputs, label):
            pos, lengths = inputs
            xs = features(tokens, pos, lengths, data["vocab"], data["bos"], False)
            x = dense_context(xs, data["vocab"], branch)
            return x, x

        enc = encoder(data["vocab"])
        ae = keras.Sequential([enc, keras.layers.Dense(data["vocab"]),
                               keras.layers.Activation("linear", dtype="float32")])
        ae.compile(keras.optimizers.Adam(.001), loss="mse",
                   jit_compile=bool(tf.config.list_physical_devices("GPU")))
        print("Pretrain", name, flush=True)
        ae.fit(ds.map(reconstruct).prefetch(1), epochs=epochs, verbose=2, shuffle=False,
               callbacks=[keras.callbacks.TerminateOnNaN(),
                          keras.callbacks.CSVLogger(folder / f"{name}.csv")])
        if not np.isfinite(ae.history.history["loss"][-1]):
            raise ValueError("Non-finite reconstruction loss")
        enc.save_weights(folder / f"{name}.weights.h5")
        del enc, ae, ds, tokens


def load_encoders(folder, vocab):
    pair = []
    for name in ("recent", "past"):
        enc = encoder(vocab)
        enc.load_weights(folder / f"{name}.weights.h5")
        enc.trainable = False
        pair.append(enc)
    return pair


def encode(xs, vocab, pair):
    parts = [enc(dense_context(xs, vocab, i), training=False) for i, enc in enumerate(pair)]
    return tf.cast(tf.concat(parts, 1), tf.float16)


def append_ratio(z, lengths, ratio):
    z = tf.cast(z, tf.float32)
    if ratio:
        indicators = tf.minimum(tf.cast(lengths[:, None], tf.float32) * RATIO6_SCALE, .25)
        z = tf.concat([z, indicators], 1)
    return z


# Fixed-size rows: 4096 float16 features followed by length and label (int32).
# Shuffle before writing, so training only needs sequential reads within shards.
def cache_split(folder, data, pair, batch, shuffle):
    folder.mkdir()
    ds, tokens = dataset(data, batch, shuffle)
    vocab = data["vocab"]

    @tf.function
    def compress(pos, lengths):
        return encode(features(tokens, pos, lengths, vocab, data["bos"], False), vocab, pair)

    steps = (len(tokens) + batch - 1) // batch
    if steps <= 0:
        raise ValueError("Empty or unknown dataset size")
    shard = -1
    for step, ((pos, lengths), labels) in enumerate(ds):
        z = tf.debugging.check_numerics(compress(pos, lengths), "Invalid encoded features")
        metadata = tf.bitcast(tf.stack([lengths, labels], 1), tf.float16)
        records = tf.concat([z, tf.reshape(metadata, [-1, 4])], 1)
        index = step * min(100, steps) // steps
        if index != shard:
            path = folder / f"{index:03}.bin"
            shard = index
        with path.open("ab") as stream:
            records.numpy().tofile(stream)


def cached_dataset(folder, batch, ratio, shuffle):
    size = 2 * LATENT * 2 + 8
    paths = sorted(folder.glob("*.bin"))
    total = sum(p.stat().st_size for p in paths)
    if not total or any(p.stat().st_size % size for p in paths):
        raise ValueError(f"Invalid cache: {folder}")
    files = tf.data.Dataset.from_tensor_slices([str(p) for p in paths])
    if shuffle:
        files = files.shuffle(len(paths), seed=42)
    ds = files.flat_map(lambda path: tf.data.FixedLengthRecordDataset(
        path, size, buffer_size=8 * 1024 * 1024))
    ds = ds.apply(tf.data.experimental.assert_cardinality(total // size))
    if shuffle:
        ds = ds.shuffle(8192, seed=42)

    def decode(records):
        z = tf.io.decode_raw(tf.strings.substr(records, 0, size - 8), tf.float16)
        z.set_shape([None, 2 * LATENT])
        meta = tf.io.decode_raw(tf.strings.substr(records, size - 8, 8), tf.int32)
        return append_ratio(z, meta[:, 0], ratio), meta[:, 1]

    return ds.batch(batch).map(decode).prefetch(1)


def build_cached(vocab, ratio):
    return keras.Sequential([
        keras.Input((2 * LATENT + 6 * int(ratio),)),
        keras.layers.Dense(1024, activation="relu"),
        keras.layers.Dense(1024, activation="relu"),
        keras.layers.Dense(vocab),
        keras.layers.Activation("linear", dtype="float32"),
    ])


def train(model, data, ratio, batch, epochs, folder):
    train_ds, train_ids = dataset(data[0], batch, True)
    valid_ds, valid_ids = dataset(data[1], batch, False)

    # Dynamic ragged ranges and unique stay outside the XLA cluster.
    model.compile(keras.optimizers.Adam(.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"], jit_compile=False)
    gpu = bool(tf.config.list_physical_devices("GPU"))
    train_step = tf.function(model.train_step, jit_compile=gpu, reduce_retracing=True)
    test_step = model.test_step

    def prepare(batch_data, tokens):
        (pos, lengths), labels = batch_data
        xs = features(tokens, pos, lengths, data[0]["vocab"], data[0]["bos"], ratio)
        return blocked(xs), labels

    model.train_step = lambda batch_data: train_step(prepare(batch_data, train_ids))
    model.test_step = lambda batch_data: test_step(prepare(batch_data, valid_ids))

    fit_predictor(model, train_ds, valid_ds, epochs, folder)


def fit_predictor(model, train_ds, valid_ds, epochs, folder):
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

    model.fit(train_ds, validation_data=valid_ds, epochs=epochs, verbose=2, shuffle=False,
                callbacks=[SaveBest(), keras.callbacks.CSVLogger(folder / "history.csv")])
    model.load_weights(folder / "best.weights.h5")


def sample(model, codec, ratio, count, limit, pair=None):
    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32)])
    def predict(history):
        n = tf.shape(history)[1]
        pos = tf.range(1, tf.shape(history)[0] + 1) * n
        # A spare element permits safe gathering even for empty prompts.
        tokens = tf.concat([tf.reshape(history, [-1]), [codec.bos_id()]], 0)
        xs = features(tokens, pos, tf.fill(tf.shape(pos), n), len(codec), codec.bos_id(), ratio and pair is None)
        if pair is not None:
            return model(append_ratio(encode(xs, len(codec), pair), xs[-1], ratio), training=False)
        return model(blocked(xs), training=False)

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
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--ae-batch", type=int, default=512)
    parser.add_argument("--ae-epochs", type=int, default=1)
    args = parser.parse_args()
    if min(args.batch, args.ae_batch, args.ae_epochs) <= 0:
        parser.error("Batch sizes and epochs must be positive")
    configure_gpu(int(os.environ.get("GPU_MIB", 3072)))
    print("Batch size:", args.batch)
    root = args.out or Path("_ex_data/impl_livedoor_hdc") / ("gen8-four-smoke" if args.smoke else "gen8")
    root.mkdir(parents=True, exist_ok=False)
    codec, training, valid, _, _ = prepare_corpus(args.db, root)
    validation = tokenize_documents(codec, valid)
    if args.smoke:
        for data in (training, validation):
            data["documents"] = dict(list(data["documents"].items())[:4])
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    shared = root / "autoencoder"
    shared.mkdir()
    epochs = 1 if args.smoke else 30
    ae_epochs = 1 if args.smoke else args.ae_epochs
    (root / "settings.json").write_text(json.dumps(dict(
        batch=args.batch, ae_batch=args.ae_batch, ae_epochs=ae_epochs, epochs=epochs,
        trials=[name for name, _, _ in TRIALS_G8]), indent=2))
    pretrain(training, shared, args.ae_batch, ae_epochs)
    keras.backend.clear_session()
    pair = load_encoders(shared, len(codec))
    cache_split(shared / "train", training, pair, args.ae_batch, True)
    cache_split(shared / "valid", validation, pair, args.ae_batch, False)
    del pair

    summary = []
    for name, compressed, ratio in TRIALS_G8:
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        folder = root / name
        folder.mkdir()
        model = build_cached(len(codec), ratio) if compressed else build(len(codec), ratio)
        print(folder, model.count_params())
        if compressed:
            model.compile(keras.optimizers.Adam(.001),
                          loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                          metrics=["accuracy"], jit_compile=bool(tf.config.list_physical_devices("GPU")))
            fit_predictor(model, cached_dataset(shared / "train", args.batch, ratio, True),
                          cached_dataset(shared / "valid", args.batch, ratio, False), epochs, folder)
        else:
            train(model, (training, validation), ratio, args.batch, epochs, folder)
        pair = load_encoders(shared, len(codec)) if compressed else None
        rows = sample(model, codec, ratio, 2 if args.smoke else 100,
                      4 if args.smoke else LIMIT, pair)
        del pair
        (folder / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        del model
        summary.append(evaluate(rows, folder.name))
        print(summary[-1])
        (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
