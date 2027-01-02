"""Position-sampled pretraining for the two Gen8 encoders."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from libs.tokenize_text import WINDOW


def positions(size, epoch, validation=False):
    """Zero-based epoch. Each permutation covers every prediction exactly once."""
    cycle, part = divmod(epoch, 4) if not validation else (0, 0)
    rng = np.random.default_rng([42, int(validation), cycle])
    order = rng.permutation(np.arange(size, dtype=np.int32))
    return np.array_split(order, 4)[part].copy()


def arrays(data):
    docs = [ids[WINDOW:] for ids in data["documents"].values()]
    tokens = np.concatenate(docs).astype(np.int32)
    lengths = np.concatenate([np.arange(len(ids), dtype=np.int32) for ids in docs])
    return tf.constant(tokens), tf.constant(lengths)


def weighted_mse(target, prediction):
    target = tf.cast(target, tf.float32)
    error = tf.square(tf.cast(prediction, tf.float32) - target)
    return tf.reduce_mean(tf.where(target > 0, 10. * error, error), axis=-1)


def restored_cosine(target, prediction):
    # Compare in original units. Empty past contexts have no direction.
    x = tf.square(target)
    y = tf.square(tf.nn.relu(prediction))
    score = tf.reduce_sum(tf.math.l2_normalize(x, 1) * tf.math.l2_normalize(y, 1), 1)
    return tf.reduce_sum(score), tf.reduce_sum(tf.cast(tf.reduce_any(x > 0, 1), tf.float32))


def write_history(folder, name, history):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def fit_branch(train, valid, folder, batch, epochs, branch, make_encoder, context, work):
    name = ("recent", "past")[branch]
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    vocab = train["vocab"]
    encoder = make_encoder(vocab)
    model = keras.Sequential([encoder, keras.layers.Dense(vocab),
                              keras.layers.Activation("linear", dtype="float32")])
    model.build((None, vocab))
    gpu = bool(tf.config.list_physical_devices("GPU"))
    model.compile(keras.optimizers.Adam(.001), loss=weighted_mse, jit_compile=gpu)
    model.optimizer.build(model.trainable_variables)
    state = tf.Variable("[]", trainable=False, dtype=tf.string)
    ckpt = tf.train.Checkpoint(net=model, optimizer=model.optimizer, history=state)
    manager = tf.train.CheckpointManager(ckpt, str(work / name), max_to_keep=1)
    if manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    history = json.loads(state.numpy().decode())
    if history:
        write_history(folder, name, history)
    best = min((r["val_loss"] for r in history), default=np.inf)
    wait = history[-1]["lr_wait"] if history else 0
    tr = arrays(train)
    va = arrays(valid)
    fixed = positions(len(va[0]), 0, True)
    print(name, "train positions", len(tr[0]), "validation", len(fixed), "/", len(va[0]),
          "completed", len(history), "batch", batch, flush=True)

    def dataset(source, order):
        tokens, lengths = source

        def lookup(pos):
            x = context(tokens, pos, tf.gather(lengths, pos), vocab, train["bos"], branch)
            return x, tf.sqrt(x)

        return tf.data.Dataset.from_tensor_slices(order).batch(batch).map(lookup).prefetch(1)

    @tf.function
    def evaluate(x, target):
        pred = model(x, training=False)
        score, n = restored_cosine(target, pred)
        return tf.stack([tf.reduce_sum(weighted_mse(target, pred)), score, n])

    validation = dataset(va, fixed)
    for i in range(len(history), epochs):
        start = time.monotonic()
        order = positions(len(tr[0]), i)
        lr = float(model.optimizer.learning_rate.numpy())
        print(f"{name} epoch {i+1}/{epochs}, {len(order)} positions, lr={lr:g}", flush=True)
        result = model.fit(dataset(tr, order), epochs=1, verbose=2, shuffle=False,
                           callbacks=[keras.callbacks.TerminateOnNaN()])
        loss = float(result.history["loss"][-1])
        if not np.isfinite(loss):
            raise ValueError("Non-finite training loss")
        sums = tf.zeros([3], tf.float32)
        for x, y in validation:
            sums += evaluate(x, y)
        total, score, count = sums.numpy()
        val = float(total / len(fixed))
        cosine = float(score / max(count, 1))
        if not np.isfinite([val, cosine]).all():
            raise ValueError("Non-finite validation")
        if val < best:
            best, wait = val, 0
            tmp = folder / f"{name}.tmp.weights.h5"
            encoder.save_weights(tmp)
            tmp.replace(folder / f"{name}.weights.h5")
        else:
            wait += 1
            if wait >= 3:
                model.optimizer.learning_rate.assign(max(.0001, lr * .5))
                wait = 0
        if i+1 in (1, 5, 10, 20):
            encoder.save_weights(folder / f"{name}-{i+1}.weights.h5")
        row = dict(epoch=i+1, positions=len(order), loss=loss, val_loss=val,
                   cosine=cosine, lr=lr, lr_wait=wait, batch=batch,
                   seconds=time.monotonic()-start)
        history.append(row)
        state.assign(json.dumps(history))
        manager.save(checkpoint_number=i+1)
        row["seconds"] = time.monotonic()-start
        write_history(folder, name, history)
        print(name, row, "best epoch", min(history, key=lambda r:r["val_loss"])["epoch"],
              flush=True)
