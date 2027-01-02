"""One Gen11 condition. Gen10 is a read-only source and baseline."""
import argparse
import csv
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import sentencepiece as sp
import tensorflow as tf
from tensorflow import keras

from experiment_scripts.sampling.run import LIMIT, SEED, TRIALS, distribution, evaluate
from gen10.runner import BLOCK
from gen11.model import K, V, RECORD_BYTES, build, features, generation_features, pack, decode
from pipelines.common import configure_gpu

ROOT = Path(os.getenv('GEN11_ROOT', '_ex_data/impl_livedoor_hdc/gen11')).resolve()
BASE = Path(os.getenv('GEN10_ROOT', '_ex_data/impl_livedoor_hdc/gen10')).resolve()
SMOKE = os.getenv('SMOKE') == '1'
EPOCHS = 1 if SMOKE else 30
BATCH = int(os.getenv('BATCH', '512'))
CACHE = Path(os.getenv('GEN11_CACHE', 'tmp/gen11_cache')).resolve() / ROOT.name


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def load_basis():
    with np.load(BASE / 'past.npz') as f:
        if f['w'].shape != (V, K) or ('skip' in f and int(f['skip']) != 0):
            raise ValueError('Expected ordinary Gen10 DWBoW past basis')
        return tf.constant(f['w'], tf.float16)


def settings():
    cfg = read(BASE / 'settings.json')
    if cfg != dict(smoke=False, batch=4096, epochs=30):
        raise ValueError('Use the original Gen10 run, without IDF or residual')
    if ROOT == BASE or BASE in ROOT.parents or CACHE == BASE or BASE in CACHE.parents:
        raise ValueError('Keep Gen10 read-only')
    files = ['train.npz', 'valid.npz', 'past.npz', 'shared/tokenizer.model', 'shared/split.json']
    return dict(source=str(BASE), cache=str(CACHE), smoke=SMOKE, epochs=EPOCHS,
                source_files={name: (BASE/name).stat().st_mtime_ns for name in files})


def corpus(split):
    with np.load(BASE / f'{split}.npz') as f:
        ids, lengths, bos = f['tokens'], f['lengths'], int(f['bos'])
    starts = np.flatnonzero(lengths == 0)
    if len(starts) != (6630 if split == 'train' else 737) or len(ids) != len(lengths):
        raise ValueError('Unexpected Gen10 split')
    if SMOKE:
        stop = starts[16 if split == 'train' else 3]
        ids, lengths = ids[:stop], lengths[:stop]
    return tf.constant(ids), tf.constant(lengths), bos


def cache(config):
    if (ROOT/'settings.json').exists() or (ROOT/'latest.keras').exists():
        raise FileExistsError('Choose a new GEN11_ROOT')
    CACHE.mkdir(exist_ok=False, parents=True)
    write(ROOT/'settings.json', config)
    start = time.monotonic()
    basis = load_basis()
    counts = {}
    for split in ('train', 'valid'):
        tokens, lengths, bos = corpus(split)
        counts[split] = len(tokens)
        positions = np.arange(len(tokens), dtype=np.int32)
        if split == 'train':
            np.random.default_rng(42).shuffle(positions)
        out = CACHE/split
        out.mkdir()
        for i, chunk in enumerate(np.array_split(positions, 100 if split == 'train' else 10)):
            path = out/f'{i:03}.bin'
            with path.open('xb') as stream:
                for offset in range(0, len(chunk), BLOCK):
                    pos = tf.constant(chunk[offset:offset+BLOCK])
                    inputs = features(tokens, lengths, bos, pos, basis)
                    pack(inputs, tf.gather(tokens, pos)).numpy().tofile(stream)
            if path.stat().st_size != RECORD_BYTES * len(chunk):
                raise ValueError('Incomplete cache shard')
            if i % 10 == 0:
                print(split, i, round(time.monotonic()-start, 1))
    stats = dict(counts=counts, seconds=time.monotonic()-start,
                 bytes=sum(counts.values())*RECORD_BYTES, record_bytes=RECORD_BYTES,
                 rss_mib=rss(), peak_mib=tf.config.experimental.get_memory_info('GPU:0')['peak']/2**20)
    write(ROOT/'cache.json', stats)
    print(stats)


def dataset(split, batch):
    files = sorted((CACHE/split).glob('*.bin'))
    n = read(ROOT/'cache.json')['counts'][split]
    if sum(f.stat().st_size for f in files) != n*RECORD_BYTES:
        raise ValueError('Incomplete cache')
    ds = tf.data.Dataset.from_tensor_slices([str(f) for f in files])
    if split == 'train':
        ds = ds.shuffle(len(files), seed=42)
    ds = ds.flat_map(lambda f: tf.data.FixedLengthRecordDataset(f, RECORD_BYTES, buffer_size=8<<20))
    ds = ds.apply(tf.data.experimental.assert_cardinality(n))
    if split == 'train':
        ds = ds.shuffle(8192, seed=42)
    return ds.batch(batch).map(decode, num_parallel_calls=2).prefetch(1)


class Timing(keras.callbacks.Callback):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def on_epoch_begin(self, epoch, logs=None):
        tf.config.experimental.reset_memory_stats('GPU:0')
        self.start = time.monotonic()

    def on_test_begin(self, logs=None):
        self.training = time.monotonic()-self.start

    def on_epoch_end(self, epoch, logs=None):
        if not np.isfinite([logs['loss'], logs['val_loss']]).all():
            raise ValueError('Non-finite loss')
        logs.update(train_seconds=self.training, seconds=time.monotonic()-self.start,
                    tokens_s=self.n/self.training,
                    peak_mib=tf.config.experimental.get_memory_info('GPU:0')['peak']/2**20)
        tmp = ROOT/'.latest.tmp.keras'
        self.model.save(tmp)
        tmp.replace(ROOT/'latest.keras')
        logs.update(rss_mib=rss(), wall_seconds=time.monotonic()-self.start)


def history(path):
    with path.open() as f:
        return [{k: float(v) for k,v in row.items()} for row in csv.DictReader(f)]


def train():
    if (ROOT/'result.json').exists() or (ROOT/'latest.keras').exists():
        raise FileExistsError('Training already started; existing model preserved')
    if BATCH < 1:
        raise ValueError('BATCH must be positive')
    stats = read(ROOT/'cache.json')
    keras.utils.set_random_seed(42)
    keras.mixed_precision.set_global_policy('mixed_float16')
    model = build()
    model.compile(keras.optimizers.Adam(.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'], jit_compile=True)
    print('Gen11 parameters', model.count_params(), 'batch', BATCH)
    start = time.monotonic()
    model.fit(dataset('train', BATCH), validation_data=dataset('valid', BATCH),
              epochs=EPOCHS, shuffle=False, verbose=2,
              callbacks=[Timing(stats['counts']['train']), keras.callbacks.CSVLogger(ROOT/'history.csv')])
    rows = history(ROOT/'history.csv')
    if len(rows) != EPOCHS:
        raise ValueError('Training incomplete')
    best = min(rows, key=lambda r:r['val_loss'])
    timed = rows[1:] or rows
    result = dict(mode='Transformer', epochs=len(rows), batch=BATCH, parameters=model.count_params(),
                  fit_seconds=time.monotonic()-start, best_epoch=int(best['epoch'])+1,
                  best_val_loss=best['val_loss'], best_val_accuracy=best['val_accuracy'],
                  final_val_loss=rows[-1]['val_loss'], final_val_accuracy=rows[-1]['val_accuracy'],
                  peak_mib=max(r['peak_mib'] for r in rows), rss_mib=rss(), cache=stats,
                  median_train_seconds=float(np.median([r['train_seconds'] for r in timed])),
                  median_tokens_s=float(np.median([r['tokens_s'] for r in timed])))
    write(ROOT/'result.json', result)
    print(result)


def generate(predict, codec, count, limit):
    histories = [[] for _ in range(count)]
    rng = [np.random.default_rng([SEED, i]) for i in range(count)]
    active = list(range(count))
    draws = 0
    start = time.monotonic()
    for step in range(limit):
        logits = predict(tf.constant([histories[i] for i in active], tf.int32)).numpy()
        draws += len(active)
        remaining = []
        for i, z in zip(active, logits):
            z[codec.bos_id()] = -np.inf
            ids, probs = distribution(z, histories[i], TRIALS[6])
            token = int(rng[i].choice(ids, p=probs))
            if token != codec.eos_id():
                histories[i].append(token)
                remaining.append(i)
        active = remaining
        if step % 500 == 0:
            print('P6', step, 'remaining', len(active))
        if not active:
            break
    elapsed = time.monotonic()-start
    rows = [dict(tokens=len(h), eos=i not in active, text=codec.decode(h).replace('<n>', '\n'))
            for i,h in enumerate(histories)]
    stats = evaluate(rows, 'Transformer')
    stats.update(epoch=EPOCHS, sampling='P6', seed=SEED, seconds=elapsed,
                 tokens_s=stats['tokens']/elapsed, draws=draws)
    return rows, stats


def sample():
    if read(ROOT/'result.json')['epochs'] != EPOCHS:
        raise ValueError('Training incomplete')
    codec = sp.SentencePieceProcessor(model_file=str(BASE/'shared/tokenizer.model'))
    if len(codec) != V:
        raise ValueError('Unexpected vocabulary')
    model = keras.models.load_model(ROOT/'latest.keras', compile=False)
    basis = load_basis()

    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32)])
    def predict(x):
        return model(generation_features(x, codec.bos_id(), basis), training=False)

    predict(tf.zeros([2, 0], tf.int32)).numpy()
    rows, stats = generate(predict, codec, 2 if SMOKE else 100, 4 if SMOKE else LIMIT)
    write(ROOT/'samples.json', rows)
    (ROOT/'generated.txt').write_text('\n\n'.join(
        f"SAMPLE{i}: {r['text']}" for i,r in enumerate(rows,1)))
    write(ROOT/'sampling_summary.json', stats)
    print(stats)


def summary():
    result = read(ROOT/'result.json')
    report = dict(smoke=SMOKE, gen11=result, generation=read(ROOT/'sampling_summary.json'))
    if not SMOKE:
        ref = BASE/'INT8'
        base = read(ref/'result.json')
        if base['cache']['counts'] != result['cache']['counts'] or base['epochs'] != EPOCHS:
            raise ValueError('Gen10 data or epoch mismatch')
        base['parameters'] = (8198+1)*1024 + 1025*1024 + 1025*V
        base['batch'] = read(BASE/'settings.json')['batch']
        report.update(gen10=base, generation_gen10=read(ref/'sampling_summary.json'),
                      throughput_change_pct=100*(result['median_tokens_s']/base['median_tokens_s']-1),
                      cache_reduction_pct=100*(1-result['cache']['bytes']/base['cache']['bytes']),
                      final_accuracy_change_pp=100*(result['final_val_accuracy']-base['final_val_accuracy']))
        curves = [history(ref/'history.csv'), history(ROOT/'history.csv')]
        for curve in curves:
            total = 0.
            for row in curve:
                total += row['seconds']
                row['cumulative_seconds'] = total
        # Compare the most recent complete validation at common elapsed times.
        points = []
        end = min(c[-1]['cumulative_seconds'] for c in curves)
        for seconds in [*range(300, int(end), 300), end]:
            point = dict(seconds=seconds)
            for key, curve in zip(('gen10','gen11'), curves):
                eligible = [r for r in curve if r['cumulative_seconds'] <= seconds]
                point[key] = eligible[-1] if eligible else None
            points.append(point)
        report['equal_time_excluding_save'] = points
    write(ROOT/'summary.json', report)
    print('Summary:', ROOT/'summary.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['cache', 'train', 'sample', 'summary'])
    stage = parser.parse_args().stage
    cfg = settings()
    if stage != 'cache' and cfg != read(ROOT/'settings.json'):
        raise ValueError('Use the same source and cache as the preparation stage')
    if stage == 'summary':
        return summary()
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('TensorFlow GPU unavailable')
    configure_gpu(int(os.getenv('GPU_MIB', '3072')))
    if stage == 'cache':
        cache(cfg)
    elif stage == 'train':
        try:
            train()
        except tf.errors.ResourceExhaustedError:
            # Only retry before a checkpoint exists, in a fresh GPU process.
            if (ROOT/'latest.keras').exists():
                raise
            print(f'Resource exhaustion before first checkpoint, batch={BATCH}', flush=True)
            raise SystemExit(75)
    else:
        sample()


if __name__ == '__main__':
    main()
