"""Gen10: fixed uncentered SVD with FP16 or INT8 cache storage."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from pipelines.common import configure_gpu
from libs.features.gen4 import RATIO6_SCALE
from libs.features.gen7 import prepare_corpus
from libs.tokenize_text import WINDOW, tokenize_documents

SMOKE = os.getenv('SMOKE') == '1'
ROOT = Path(os.environ.get('GEN10_ROOT', '_ex_data/impl_livedoor_hdc/gen10'))
V = 24576
BLOCK = 1024
BATCH = int(os.getenv('BATCH', '4096'))
EPOCHS = 1 if SMOKE else 30
GROUP = 128
K = 4096
RANK = K + 256


def prepare():
    codec, training, valid, _, _ = prepare_corpus(Path('_data/impl_preprocessing/texts.sqlite3'), ROOT)
    for name, data in [('train', training), ('valid', tokenize_documents(codec, valid))]:
        docs = [ids[WINDOW:] for ids in data['documents'].values()]
        if SMOKE:
            docs = docs[:16 if name == 'train' else 3]
        lengths = np.concatenate([np.arange(len(doc), dtype=np.int32) for doc in docs])
        print(name, len(docs), len(lengths), lengths.max())
        np.savez(ROOT / f'{name}.npz', tokens=np.concatenate(docs).astype(np.int32),
                 lengths=lengths, bos=data['bos'])



def corpus(split):
    with np.load(ROOT / f'{split}.npz') as src:
        return (tf.constant(src['tokens']), tf.constant(src['lengths']), int(src['bos']))


@tf.function
def context(tokens, lengths, bos, pos, past, idf=None):
    n = tf.gather(lengths, pos)
    size = tf.size(n)
    if past:
        offsets = tf.ragged.range(tf.maximum(n - WINDOW, 0))
        rows = tf.cast(offsets.value_rowids(), tf.int32)
        x = offsets.flat_values
        ids = tf.gather(tokens, tf.gather(pos, rows) - WINDOW - 1 - x)
        weights = .02 + .98 / tf.square(1 + tf.cast(x, tf.float32) / 32)
        if idf is not None:
            weights *= tf.gather(idf, ids)
    else:
        d = tf.range(1, WINDOW + 1)
        ids = tf.gather(tokens, tf.maximum(pos[:, None] - d, 0))
        ids = tf.where(d <= n[:, None], ids, bos)
        rows = tf.broadcast_to(tf.range(size)[:, None], tf.shape(ids))
        weights = tf.broadcast_to(1 / tf.cast(d, tf.float32), tf.shape(ids))
    result = tf.scatter_nd(tf.stack([rows, ids], -1), weights, [size, V])
    return .5 * tf.math.log1p(result) if past else result


def past_idf():
    if not json.loads((ROOT / 'settings.json').read_text()).get('past_idf'):
        return None
    values = np.load(ROOT / 'shared/idf.npy')
    if values.shape != (V,) or not np.isfinite(values).all() or values.min() < 1:
        raise ValueError('Invalid IDF')
    return tf.constant(values, tf.float32)


def select_components(values, vectors, k, skip):
    """eigh is ascending. Discard the largest skip eigenvalues, then take k."""
    end = int(values.shape[0]) - skip
    if skip < 0 or not 0 < k <= end:
        raise ValueError('Invalid SVD component range')
    return (tf.reverse(vectors[:, end-k:end], axis=[1]),
            tf.reduce_sum(values[end-k:end]), tf.reduce_sum(values[end:]))


def basis(past):
    """Randomized right singular subspace, computed only on training rows."""
    start = time.monotonic()
    data = corpus('train')
    idf = past_idf() if past else None
    name = 'past' if past else 'recent'

    def blocks():
        for i in range(0, len(data[0]), BLOCK):
            yield context(*data, tf.range(i, min(i + BLOCK, len(data[0]))), past, idf)

    omega = tf.random.stateless_normal([V, RANK], [42, 0])
    sketch = tf.Variable(tf.zeros_like(omega))
    energy = tf.Variable(0.)
    for i, x in enumerate(blocks()):
        sketch.assign_add(tf.matmul(x, x @ omega, transpose_a=True))
        energy.assign_add(tf.reduce_sum(tf.square(x)))
        if i % 100 == 0:
            print(name, 'sketch', i, float(energy), round(time.monotonic()-start, 1))
    del omega, x
    q, _ = tf.linalg.qr(sketch)
    del sketch
    gram = tf.Variable(tf.zeros([RANK, RANK]))
    for i, x in enumerate(blocks()):
        y = x @ q
        gram.assign_add(tf.matmul(y, y, transpose_a=True))
        if i % 100 == 0:
            print(name, 'gram', i, float(gram[0, 0]), round(time.monotonic()-start, 1))
    values, vectors = tf.linalg.eigh(gram)
    skip = json.loads((ROOT / 'settings.json').read_text()).get('past_skip', 0) if past else 0
    selected, retained, excluded = select_components(values, vectors, K, skip)
    w = q @ selected
    ratio = retained / energy
    if skip:
        print('Selected components', skip+1, 'through', skip+K, 'excluded energy', float(excluded/energy))
    tf.debugging.assert_all_finite(w, 'projection')
    print(name, 'SVD', float(ratio), time.monotonic()-start)
    np.savez(ROOT / f'{name}.npz', w=w.numpy(), energy=float(ratio),
             skip=skip, excluded_energy=float(excluded / energy),
             seconds=time.monotonic()-start)


def record_bytes(mode):
    return 8 + (2*K + 4*(2*K//GROUP) if mode == 'INT8' else 4*K)


def quantize(values):
    groups = tf.reshape(tf.cast(values, tf.float32), [-1, 2*K//GROUP, GROUP])
    scales = tf.reduce_max(tf.abs(groups), axis=2) / 127.
    rounded = tf.round(tf.math.divide_no_nan(groups, scales[:, :, None]))
    codes = tf.cast(tf.clip_by_value(rounded, -127., 127.), tf.int8)
    return tf.reshape(codes, [-1, 2*K]), scales


def pack(values, meta, mode):
    if mode == 'INT8':
        codes, scales = quantize(values)
        parts = [codes, tf.reshape(tf.bitcast(scales, tf.int8), [-1, 4*(2*K//GROUP)])]
    else:
        parts = [tf.reshape(tf.bitcast(values, tf.int8), [-1, 4*K])]
    return tf.concat(parts + [tf.reshape(tf.bitcast(meta, tf.int8), [-1, 8])], 1)


def cache(mode):
    start = time.monotonic()
    folder = ROOT / mode
    folder.mkdir(exist_ok=True)
    if (folder / 'cache.json').exists():
        raise FileExistsError('Cache already prepared')
    idf = past_idf()
    matrices = []
    for name in ['recent', 'past']:
        with np.load(ROOT / f'{name}.npz') as f:
            matrices.append(tf.constant(f['w'], tf.float16))
    counts = {}
    for split in ['train', 'valid']:
        data = corpus(split)
        counts[split] = len(data[0])
        order = np.arange(len(data[0]), dtype=np.int32)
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
                    for past, w in zip([False, True], matrices):
                        x = context(*data, pos, past, idf)
                        parts.append(tf.cast(x, tf.float16) @ w)
                        del x
                    values = tf.concat(parts, axis=1)
                    tf.debugging.assert_all_finite(values, 'cache overflow')
                    meta = tf.stack([tf.gather(data[1], pos), tf.gather(data[0], pos)], 1)
                    pack(values, meta, mode).numpy().tofile(stream)
            path.with_suffix('.tmp').replace(path)
            if shard % 10 == 0:
                print(mode, split, shard, round(time.monotonic()-start, 1))
    stats = dict(counts=counts, seconds=time.monotonic()-start,
                 bytes=sum(counts.values())*record_bytes(mode))
    (folder / 'cache.json').write_text(json.dumps(stats, indent=2))
    print(stats)


def decode(records, mode):
    def read(offset, width, dtype):
        raw = tf.io.decode_raw(tf.strings.substr(records, offset, width), dtype)
        return tf.ensure_shape(raw, [None, width // dtype.size])
    inputs = {}
    if mode == 'INT8':
        inputs['features'] = read(0, 2*K, tf.int8)
        inputs['scales'] = read(2*K, 4*(2*K//GROUP), tf.float32)
    else:
        inputs['features'] = read(0, 4*K, tf.float16)
    meta = read(record_bytes(mode)-8, 8, tf.int32)
    inputs['length'] = meta[:, :1]
    return inputs, meta[:, 1]


def dataset(mode, split):
    folder = ROOT / mode
    files = sorted((folder / split).glob('*.bin'))
    n = json.loads((folder / 'cache.json').read_text())['counts'][split]
    size = record_bytes(mode)
    if sum(f.stat().st_size for f in files) != n*size:
        raise ValueError('Incomplete cache')
    ds = tf.data.Dataset.from_tensor_slices([str(f) for f in files])
    if split == 'train':
        ds = ds.shuffle(len(files), seed=42)
    ds = ds.flat_map(lambda f: tf.data.FixedLengthRecordDataset(f, size, buffer_size=8<<20))
    ds = ds.apply(tf.data.experimental.assert_cardinality(n))
    if split == 'train':
        ds = ds.shuffle(8192, seed=42)
    return ds.batch(BATCH).map(lambda rows: decode(rows, mode),
                               num_parallel_calls=2).prefetch(1)


@tf.keras.utils.register_keras_serializable(package='gen10')
class Restore(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        kwargs['autocast'] = False
        super().__init__(**kwargs)

    def call(self, inputs):
        x = inputs['features']
        if 'scales' in inputs:
            groups = tf.reshape(x, [-1, 2*K//GROUP, GROUP])
            restored = tf.cast(groups, tf.float32) * inputs['scales'][:, :, None]
            x = tf.cast(tf.reshape(restored, [-1, 2*K]), tf.float16)
        ratio = tf.minimum(tf.cast(inputs['length'], tf.float32)*RATIO6_SCALE, .25)
        return tf.concat([x, tf.cast(ratio, tf.float16)], axis=1)


def build(mode):
    keras = tf.keras
    inputs = dict(features=keras.Input((2*K,), dtype='int8' if mode == 'INT8' else 'float16',
                                       name='features'),
                  length=keras.Input((1,), dtype='int32', name='length'))
    if mode == 'INT8':
        inputs['scales'] = keras.Input((2*K//GROUP,), dtype='float32', name='scales')
    x = Restore(autocast=False)(inputs)
    for seed in [42, 43]:
        x = keras.layers.Dense(1024, activation='relu',
                               kernel_initializer=keras.initializers.GlorotUniform(seed))(x)
    logits = keras.layers.Dense(V, kernel_initializer=keras.initializers.GlorotUniform(44))(x)
    model = keras.Model(inputs, keras.layers.Activation('linear', dtype='float32')(logits))
    model.compile(keras.optimizers.Adam(.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'], jit_compile=True)
    return model


def train(mode):
    folder = ROOT / mode
    tf.keras.utils.set_random_seed(42)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    model = build(mode)
    n = json.loads((folder / 'cache.json').read_text())['counts']['train']
    print(mode, 'parameters', model.count_params())

    class Timing(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.start = time.monotonic()
            tf.config.experimental.reset_memory_stats('GPU:0')

        def on_test_begin(self, logs=None):
            self.training = time.monotonic() - self.start

        def on_epoch_end(self, epoch, logs=None):
            if not np.isfinite([logs['loss'], logs['val_loss']]).all():
                raise ValueError('Non-finite loss')
            logs['train_seconds'] = self.training
            logs['seconds'] = time.monotonic() - self.start
            logs['tokens_s'] = n / self.training
            logs['peak_mib'] = tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2**20

            # Keep the previous checkpoint intact until the new archive is complete.
            tmp = folder / '.latest.tmp.keras'
            self.model.save(tmp)
            tmp.replace(folder / 'latest.keras')

    callbacks = [
        Timing(),
        tf.keras.callbacks.CSVLogger(folder / 'history.csv'),
    ]
    start = time.monotonic()
    model.fit(dataset(mode, 'train'), validation_data=dataset(mode, 'valid'),
              epochs=EPOCHS, verbose=2, callbacks=callbacks, shuffle=False)
    elapsed = time.monotonic()-start
    with (folder / 'history.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EPOCHS or not (folder / 'latest.keras').exists():
        raise ValueError('Training incomplete')
    best = min(rows, key=lambda r: float(r['val_loss']))
    timed = rows[1:] or rows
    result = dict(mode=mode, epochs=len(rows), fit_seconds=elapsed,
                  best_epoch=int(best['epoch'])+1, best_val_loss=float(best['val_loss']),
                  best_val_accuracy=float(best['val_accuracy']),
                  final_val_accuracy=float(rows[-1]['val_accuracy']),
                  final_val_loss=float(rows[-1]['val_loss']),
                  median_train_seconds=float(np.median([float(r['train_seconds']) for r in timed])),
                  median_tokens_s=float(np.median([float(r['tokens_s']) for r in timed])),
                  peak_mib=max(float(r['peak_mib']) for r in rows),
                  cache=json.loads((folder / 'cache.json').read_text()))
    (folder / 'result.json').write_text(json.dumps(result, indent=2))
    print(result)


def sample(mode):
    import sentencepiece as sp
    from experiment_scripts.sampling.run import LIMIT, SEED, TRIALS, distribution, evaluate

    folder = ROOT / mode
    if json.loads((folder / 'result.json').read_text())['epochs'] != EPOCHS:
        raise ValueError('Training incomplete')
    codec = sp.SentencePieceProcessor(model_file=str(ROOT / 'shared/tokenizer.model'))
    model = tf.keras.models.load_model(folder / 'latest.keras', compile=False)
    idf = past_idf()
    basis_pair = []
    for name in ('recent', 'past'):
        with np.load(ROOT / f'{name}.npz') as f:
            basis_pair.append(tf.constant(f['w'], tf.float16))

    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32)])
    def predict(history):
        # One trailing BOS per row gives context() a valid target position at n=0.
        n = tf.shape(history)[1]
        size = tf.shape(history)[0]
        pos = tf.range(size) * (n + 1) + n
        tokens = tf.reshape(tf.pad(history, [[0, 0], [0, 1]], constant_values=codec.bos_id()), [-1])
        lengths = tf.fill(tf.shape(tokens), n)
        parts = []
        for past, w in zip((False, True), basis_pair):
            x = context(tokens, lengths, codec.bos_id(), pos, past, idf)
            parts.append(tf.cast(x, tf.float16) @ w)
        values = tf.concat(parts, 1)
        inputs = {'length': tf.fill([size, 1], n), 'features': values}
        if mode == 'INT8':
            inputs['features'], inputs['scales'] = quantize(values)
        return model(inputs, training=False)

    count, limit = (2, 4) if SMOKE else (100, LIMIT)
    histories = [[] for _ in range(count)]
    rng = [np.random.default_rng([SEED, i]) for i in range(count)]
    active = list(range(count))
    for step in range(limit):
        logits = predict(tf.constant([histories[i] for i in active], tf.int32)).numpy()
        pending = []
        for i, z in zip(active, logits):
            z[codec.bos_id()] = -np.inf
            ids, probs = distribution(z, histories[i], TRIALS[6])
            token = int(rng[i].choice(ids, p=probs))
            if token != codec.eos_id():
                histories[i].append(token)
                pending.append(i)
        active = pending
        if step % 500 == 0:
            print(mode, 'P6', step, 'remaining', len(active))
        if not active:
            break
    rows = [dict(tokens=len(h), eos=i not in active, text=codec.decode(h).replace('<n>', '\n'))
            for i, h in enumerate(histories)]
    (folder / 'samples.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    (folder / 'generated.txt').write_text('\n\n'.join(
        f"SAMPLE{i}: {r['text']}" for i, r in enumerate(rows, 1)))
    stats = dict(evaluate(rows, mode), epoch=EPOCHS, sampling='P6', seed=SEED)
    (folder / 'sampling_summary.json').write_text(json.dumps(stats, indent=2))
    print(stats)


def clean(mode):
    folder = ROOT / mode
    if json.loads((folder / 'result.json').read_text())['epochs'] != EPOCHS:
        raise ValueError('Cache still required')
    for split in ['train', 'valid']:
        for p in (folder / split).glob('???.bin'):
            p.unlink()


def summarize():
    a, b = [json.loads((ROOT / m / 'result.json').read_text()) for m in ('FP16', 'INT8')]
    summary = dict(conditions=[a, b],
                   cache_reduction_pct=100*(1-b['cache']['bytes']/a['cache']['bytes']),
                   throughput_change_pct=100*(b['median_tokens_s']/a['median_tokens_s']-1),
                   accuracy_change_pp=100*(b['final_val_accuracy']-a['final_val_accuracy']))
    print(json.dumps(summary, indent=2))
    (ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'recent', 'past', 'cache', 'train', 'clean', 'sample', 'summary'])
    parser.add_argument('mode', choices=['FP16', 'INT8'], nargs='?')
    args = parser.parse_args()
    if args.stage in ('cache', 'train', 'clean', 'sample') and not args.mode:
        parser.error('Specify FP16 or INT8')
    settings = dict(smoke=SMOKE, batch=BATCH, epochs=EPOCHS)
    path = ROOT / 'settings.json'
    if args.stage == 'prepare':
        prepare()
        path.write_text(json.dumps(settings))
        return
    saved = json.loads(path.read_text())
    if saved.get('past_skip'):
        if (saved.get('past_idf') or saved['past_skip'] != 256
                or args.stage not in ('past', 'cache', 'train', 'clean', 'sample')
                or args.mode not in (None, 'INT8')):
            raise ValueError('Residual trial requires INT8 without IDF')
        settings['past_skip'] = 256
    if saved.get('past_idf'):
        if args.stage not in ('past', 'cache', 'train', 'clean', 'sample') or args.mode not in (None, 'INT8'):
            raise ValueError('IDF trial is INT8 only')
        settings['past_idf'] = True
    if saved != settings:
        raise ValueError('Use identical settings for both trials')
    if args.stage == 'summary':
        return summarize()
    if args.stage == 'clean':
        return clean(args.mode)
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('TensorFlow GPU unavailable')
    configure_gpu(int(os.getenv('GPU_MIB', '3072')))
    if args.stage in ('recent', 'past'):
        if (ROOT / f'{args.stage}.npz').exists():
            raise FileExistsError('Do not change shared basis between trials')
        basis(args.stage == 'past')
    elif args.stage == 'sample':
        sample(args.mode)
    elif args.stage == 'cache':
        cache(args.mode)
    elif args.stage == 'train':
        if (ROOT / args.mode / 'result.json').exists():
            raise FileExistsError('Trial already complete')
        train(args.mode)


if __name__ == '__main__':
    main()
