"""Gen9: centered PCA versus uncentered truncated SVD."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from gen8.runner import build_cached, cached_dataset, fit_predictor
from libs.features.gen7 import prepare_corpus
from libs.tokenize_text import WINDOW, tokenize_documents

ROOT = Path('_ex_data/impl_livedoor_hdc/gen9')
V, K = 24576, 2048


def prepare():
    codec, training, valid, _, _ = prepare_corpus(Path('_data/impl_preprocessing/texts.sqlite3'), ROOT)
    for name, data in [('train', training), ('valid', tokenize_documents(codec, valid))]:
        docs = [ids[WINDOW:] for ids in data['documents'].values()]
        lengths = np.concatenate([np.arange(len(doc), dtype=np.int32) for doc in docs])
        print(name, len(docs), len(lengths), lengths.max())
        np.savez(ROOT / f'{name}.npz', tokens=np.concatenate(docs).astype(np.int32),
                 lengths=lengths, bos=data['bos'])



BLOCK = 4096
RANK = K + 256


def corpus(split):
    with np.load(ROOT / f'{split}.npz') as src:
        return (tf.constant(src['tokens']), tf.constant(src['lengths']), int(src['bos']))


@tf.function
def context(tokens, lengths, bos, pos, past):
    n = tf.gather(lengths, pos)
    size = tf.size(n)
    if past:
        offsets = tf.ragged.range(tf.maximum(n - WINDOW, 0))
        rows = tf.cast(offsets.value_rowids(), tf.int32)
        x = offsets.flat_values
        ids = tf.gather(tokens, tf.gather(pos, rows) - WINDOW - 1 - x)
        weights = .02 + .98 / tf.square(1 + tf.cast(x, tf.float32) / 32)
    else:
        d = tf.range(1, WINDOW + 1)
        ids = tf.gather(tokens, tf.maximum(pos[:, None] - d, 0))
        ids = tf.where(d <= n[:, None], ids, bos)
        rows = tf.broadcast_to(tf.range(size)[:, None], tf.shape(ids))
        weights = tf.broadcast_to(1 / tf.cast(d, tf.float32), tf.shape(ids))
    result = tf.scatter_nd(tf.stack([rows, ids], -1), weights, [size, V])
    return .5 * tf.math.log1p(result) if past else result


def blocks(data, past):
    for i in range(0, len(data[0]), BLOCK):
        yield context(*data, tf.range(i, min(i + BLOCK, len(data[0]))), past)


def bases(past):
    start = time.monotonic()
    data = corpus('train')
    n = len(data[0])
    name = 'past' if past else 'recent'
    omega = tf.random.stateless_normal([V, RANK - 1], [42, 0])
    sketch = tf.Variable(tf.zeros_like(omega))
    total = tf.Variable(tf.zeros([V]))
    energy = tf.Variable(0.)
    for i, x in enumerate(blocks(data, past)):
        sketch.assign_add(tf.matmul(x, x @ omega, transpose_a=True))
        total.assign_add(tf.reduce_sum(x, 0))
        energy.assign_add(tf.reduce_sum(tf.square(x)))
        if i % 100 == 0:
            print(name, 'sketch', i, float(energy), round(time.monotonic()-start, 1))
    mean = total / n
    q, _ = tf.linalg.qr(tf.concat([total[:, None], sketch], 1))
    print(name, 'QR', float(q[0, 0]), time.monotonic()-start)
    gram = tf.Variable(tf.zeros([RANK, RANK]))
    for i, x in enumerate(blocks(data, past)):
        y = x @ q
        gram.assign_add(tf.matmul(y, y, transpose_a=True))
        if i % 200 == 0:
            print(name, 'gram', i, float(gram[0, 0]), round(time.monotonic()-start, 1))
    for mode in ['PCA', 'SVD']:
        mu = mean if mode == 'PCA' else tf.zeros_like(mean)
        shift = tf.linalg.matvec(q, mu, transpose_a=True)
        cov = gram / n - shift[:, None] * shift[None, :]
        values, vectors = tf.linalg.eigh(cov)
        w = q @ tf.reverse(vectors[:, -K:], axis=[1])
        ratio = tf.reduce_sum(values[-K:]) / (energy/n - tf.reduce_sum(mu**2))
        tf.debugging.assert_all_finite(w, 'projection')
        print(name, mode, float(ratio), time.monotonic()-start)
        np.savez(ROOT / f'{mode}-{name}.npz', w=w.numpy(), mean=mu.numpy(),
                 energy=float(ratio), seconds=time.monotonic()-start)


def cache(mode):
    start = time.monotonic()
    projection = []
    for name in ['recent', 'past']:
        with np.load(ROOT / f'{mode}-{name}.npz') as f:
            w = tf.constant(f['w'])
            offset = tf.linalg.matvec(w, f['mean'], transpose_a=True)
            projection.append((tf.cast(w, tf.float16), offset))
    folder = ROOT / mode
    folder.mkdir(exist_ok=True)
    for split in ['train', 'valid']:
        data = corpus(split)
        n = len(data[0])
        order = np.arange(n, dtype=np.int32)
        if split == 'train':
            np.random.default_rng(42).shuffle(order)
        out = folder / split
        out.mkdir(exist_ok=True)
        for shard, positions in enumerate(np.array_split(order, 100 if split == 'train' else 10)):
            path = out / f'{shard:03}.bin'
            with path.with_suffix('.tmp').open('wb') as stream:
                for i in range(0, len(positions), BLOCK):
                    pos = tf.constant(positions[i:i+BLOCK])
                    parts = []
                    for past, (w, offset) in zip([False, True], projection):
                        x = context(*data, pos, past)
                        z = tf.cast(tf.cast(x, tf.float16) @ w, tf.float32) - offset
                        parts.append(tf.cast(z, tf.float16))
                    values = tf.concat(parts, axis=1)
                    tf.debugging.assert_all_finite(values, 'cache overflow')
                    meta = tf.stack([tf.gather(data[1], pos), tf.gather(data[0], pos)], 1)
                    tf.concat([values, tf.reshape(tf.bitcast(meta, tf.float16), [-1, 4])], 1).numpy().tofile(stream)
            path.with_suffix('.tmp').replace(path)
            if shard % 10 == 0:
                print(mode, split, shard, round(time.monotonic()-start, 1))
    (folder / 'cache.json').write_text(json.dumps(dict(seconds=time.monotonic()-start)))


def train(mode):
    folder = ROOT / mode
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    for split in ['train', 'valid']:
        size = sum(p.stat().st_size for p in (folder / split).glob('*.bin'))
        with np.load(ROOT / f'{split}.npz') as src:
            if size != len(src['tokens']) * (4*K+8):
                raise ValueError(f'Incomplete {split} cache')
    model = build_cached(V, True)
    model.compile(tf.keras.optimizers.Adam(.001),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'], jit_compile=True)
    print(mode, 'training', model.count_params())
    fit_predictor(model, cached_dataset(folder / 'train', BLOCK, True, True),
                  cached_dataset(folder / 'valid', BLOCK, True, False), 3, folder)
    with (folder / 'history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3 or not all(np.isfinite(float(row['loss'])) for row in rows):
        raise ValueError('Training incomplete')
    print(mode, rows[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'recent', 'past', 'cache', 'train', 'clean'])
    parser.add_argument('mode', nargs='?', choices=['PCA', 'SVD'])
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage in ('recent', 'past'):
        bases(args.stage == 'past')
    elif args.mode is None:
        parser.error('mode required')
    elif args.stage == 'cache':
        cache(args.mode)
    elif args.stage == 'train':
        train(args.mode)
    else:
        folder = ROOT / args.mode
        if not (folder / 'best.weights.h5').exists() or len((folder / 'history.csv').read_text().splitlines()) != 4:
            raise ValueError('Keep cache until training completes')
        for split in ['train', 'valid']:
            for p in (folder / split).glob('???.bin'):
                p.unlink()


if __name__ == '__main__':
    main()
