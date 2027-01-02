"""Matched livedoor runs with frozen autoencoders or Gather."""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import sentencepiece as sp
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from experiment_scripts.sampling.run import LIMIT, SEED, TRIALS, distribution, evaluate
from libs.features.gen4 import RATIO6_SCALE
from libs.features.gen7 import prepare_corpus
from pipelines.common import configure_gpu
from gen8 import ae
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


def encoder(vocab, activation="leaky_relu"):
    act = keras.layers.LeakyReLU(negative_slope=.1) if activation == "leaky_relu" else "relu"
    return keras.Sequential([keras.Input((vocab,)), keras.layers.Dense(LATENT, activation=act)])


def context(tokens, pos, lengths, vocab, bos, branch):
    xs = features(tokens, pos, lengths, vocab, bos, False)
    return dense_context(xs, vocab, branch)


def pretrain(data, folder, batch, epochs, only=None, *, validation, work=None):
    config = folder / "ae.json"
    settings = dict(activation="leaky_relu", slope=.1, weight=10, target="sqrt",
                    sample_fraction=.25, seed=42, latent=LATENT)
    if config.exists():
        if json.loads(config.read_text()) != settings:
            raise ValueError("AE settings changed")
    else:
        if list(folder.glob("*.weights.h5")):
            raise ValueError("Cannot overwrite legacy encoders")
        config.write_text(json.dumps(settings, indent=2))
    for branch, name in enumerate(("recent", "past")):
        if only is None or only == name:
            ae.fit_branch(data, validation, folder, batch, epochs, branch, encoder,
                          context, work or folder / "checkpoints")


def load_encoders(folder, vocab):
    config = folder / "ae.json"
    activation = json.loads(config.read_text())["activation"] if config.exists() else "relu"
    pair = []
    for name in ("recent", "past"):
        enc = encoder(vocab, activation)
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


def restore_corpus(root, db):
    saved = root / "shared"
    codec = sp.SentencePieceProcessor(model_file=str(saved / "tokenizer.model"))
    split = json.loads((saved / "split.json").read_text())
    if len(codec) != 24576 or [len(split[k]) for k in ("train", "valid")] != [6630, 737]:
        raise ValueError("Unexpected corpus or vocabulary")
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        docs = {k: v.strip() for k, v in conn.execute(
            "SELECT source_key, normalized FROM texts WHERE source_category='livedoor'") if v.strip()}
    if set(split["train"] + split["valid"]) != set(docs) or len(docs) != 7367:
        raise ValueError("Saved split does not match database")
    return (codec, *(tokenize_documents(codec, {k: docs[k] for k in split[key]})
                     for key in ("train", "valid")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--ae-batch", type=int)
    parser.add_argument("--ae-epochs", type=int, choices=range(1, 21))
    parser.add_argument("--reuse-shared", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--branch", choices=("recent", "past"), help=argparse.SUPPRESS)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--pretrain-only", action="store_true")
    stages.add_argument("--skip-pretrain", action="store_true")
    args = parser.parse_args()
    root = args.out or Path("_ex_data/impl_livedoor_hdc") / (
        "gen8-quarter-smoke" if args.smoke else "gen8-quarter")
    shared = root / "autoencoder"
    settings = root / "settings.json"
    if args.resume:
        cfg = json.loads(settings.read_text())
        if cfg.get("scheme") != "quarter-v1" or args.reuse_shared:
            parser.error("Incompatible output directory or split")
        if args.db and str(args.db.resolve()) != cfg["db"]:
            parser.error("Database changed")
        args.smoke = cfg["epochs"] == 1
    else:
        if args.skip_pretrain or args.branch:
            parser.error("This stage requires --resume")
        db = args.db or Path("_data/impl_preprocessing/texts.sqlite3")
        cfg = dict(scheme="quarter-v1", db=str(db.resolve()), batch=args.batch or 4096,
                   ae_batch=args.ae_batch or 512, ae_epochs=1 if args.smoke else 20,
                   epochs=1 if args.smoke else 30, trials=[t[0] for t in TRIALS_G8],
                   work=str((Path("tmp/gen8_work") / root.resolve().as_posix().lstrip("/")).resolve()))
        root.mkdir(parents=True, exist_ok=False)
        shared.mkdir()
        Path(cfg["work"]).mkdir(parents=True, exist_ok=False)
        if args.reuse_shared:
            (root / "shared").mkdir()
            for filename in ("split.json", "tokenizer.model"):
                shutil.copy2(args.reuse_shared / filename, root / "shared" / filename)
        else:
            prepare_corpus(db, root)
        settings.write_text(json.dumps(cfg, indent=2))
    work = Path(cfg["work"])
    if not work.is_dir():
        raise ValueError("Missing Linux work directory")
    epochs = cfg["epochs"]
    args.batch = args.batch if args.batch is not None else cfg["batch"]
    args.ae_batch = args.ae_batch if args.ae_batch is not None else cfg["ae_batch"]
    if min(args.batch, args.ae_batch) <= 0:
        parser.error("Batch sizes must be positive")
    if args.ae_epochs and args.ae_epochs != cfg["ae_epochs"]:
        parser.error("Use 20 AE epochs for production or --smoke for one")
    if not args.branch and not args.skip_pretrain:
        for name in ("recent", "past"):
            for batch in sorted({args.ae_batch, *[n for n in (256, 128) if n < args.ae_batch]}, reverse=True):
                cmd = [sys.executable, "-u", __file__, "--out", str(root), "--resume",
                       "--branch", name, "--ae-batch", str(batch)]
                oom = False
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True) as child:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        oom |= any(k in line.lower() for k in ("out of memory", "resource_exhausted",
                                                               "oom when", "failed to allocate"))
                if not child.returncode:
                    break
                if not oom:
                    raise SystemExit(child.returncode)
                print(f"OOM {name} batch={batch}", flush=True)
            else:
                raise RuntimeError("AE batch retries exhausted")
        if args.pretrain_only:
            print("Both encoders complete. Stopped before cache generation.", flush=True)
            return

    configure_gpu(int(os.environ.get("GPU_MIB", 3072)))
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    codec, training, validation = restore_corpus(root, Path(cfg["db"]))
    if args.smoke:
        for data in (training, validation):
            data["documents"] = dict(list(data["documents"].items())[:4])
    if args.branch:
        pretrain(training, shared, args.ae_batch, cfg["ae_epochs"], only=args.branch,
                 validation=validation, work=work / "checkpoints")
        return
    for name in ("recent", "past"):
        if len((shared / f"{name}.csv").read_text().splitlines()) != cfg["ae_epochs"] + 1:
            raise ValueError(f"Incomplete AE: {name}")
    pair = load_encoders(shared, len(codec))
    cache = work / "cache"
    cache.mkdir()
    cache_split(cache / "train", training, pair, args.ae_batch, True)
    cache_split(cache / "valid", validation, pair, args.ae_batch, False)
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
            fit_predictor(model, cached_dataset(cache / "train", args.batch, ratio, True),
                          cached_dataset(cache / "valid", args.batch, ratio, False), epochs, folder)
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
