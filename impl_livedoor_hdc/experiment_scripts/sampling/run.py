"""Run matched sampling trials using empty prompts and independent per-article RNGs."""
import csv
import time
import json
import re
import sys
from pathlib import Path

import numpy as np
import sentencepiece as sp

BASE = Path(__file__).resolve().parents[3] / "_ex_data/impl_livedoor_hdc"
G6 = BASE / "gen6_test/shards-1"
SEED, LIMIT = 20261222, 6452
# Temperature, top-k, top-p, repetition penalty (128 tokens), min-p
TRIALS = [
    (.5, 0, 1, 1, 0), (1, 0, 1, 1, 0), (.7, 0, 1, 1, 0),
    (.7, 40, 1, 1, 0), (.7, 0, .90, 1, 0), (.7, 40, .90, 1, 0),
    (.7, 40, .90, 1.10, 0), (.7, 40, .90, 1.20, 0),
    (.7, 0, 1, 1, .05), (.7, 0, 1, 1, .10),
]


def distribution(logits, history, params):
    temp, k, p, penalty, minimum = params
    z = logits.astype(np.float64)
    if penalty != 1 and history:
        ids = np.unique(history[-128:])
        v = z[ids]
        z[ids] = np.where(v < 0, v * penalty, v / penalty)
    if k:
        k = min(k, len(z))
        ids = np.argpartition(-z, k - 1)[:k]
    elif minimum:
        ids = np.flatnonzero(z >= z.max() + temp * np.log(minimum))
    else:
        ids = np.arange(len(z))
    if p < 1:
        ids = ids[np.argsort(-z[ids], kind="stable")]
    w = np.exp((z[ids] - z[ids].max()) / temp)
    if p < 1:
        end = np.searchsorted(w.cumsum(), p * w.sum()) + 1
        ids, w = ids[:end], w[:end]
    order = np.argsort(ids) if k or p < 1 else slice(None)
    return ids[order], w[order] / w.sum()


def evaluate(rows, name):
    sizes = [r["tokens"] for r in rows]
    repeat = []
    for r in rows:
        lines = [s.strip() for s in r["text"].splitlines()
                 if re.match(r"^■ *(関連|おすすめ|オススメ)", s.strip())]
        repeat.append(len(lines) - len(set(lines)))
    return dict(pattern=name, articles=len(rows), eos=sum(r["eos"] for r in rows),
                tokens=sum(sizes), median=np.median(sizes), p90=np.percentile(sizes, 90),
                repeat_articles=sum(n > 0 for n in repeat), duplicates=sum(repeat),
                per_10k=round(10000 * sum(repeat) / max(1, sum(sizes)), 3))


def main(name, gen7=None):
    import tensorflow as tf
    from libs.features.gen4 import SplitContext

    gpu = tf.config.list_physical_devices("GPU")[0]
    tf.config.set_logical_device_configuration(
        gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=1536)])
    out = gen7 / name if gen7 else BASE / "sampling" / name
    out.mkdir(parents=True, exist_ok=True)
    src = G6 / name if name == "G6-RATIO6" else out
    assert len(json.loads((src / "SR2000/metadata.json").read_text())["history"]) == 30
    tokenizer = gen7 / "shared/tokenizer.model" if gen7 else G6 / "shared/SR1000/tokenizer.model"
    codec = sp.SentencePieceProcessor(model_file=str(tokenizer))
    with np.load(src / ("basis.npz" if gen7 else "SR1100/basis.npz")) as b:
        basis = b["vectors"], b["projection"], json.loads(str(b["split"])), b.get("idf")
    checkpoint = src / "SR2000/model.keras"
    if gen7:
        state = json.loads((src / "SR2000/metadata.json").read_text())
        checkpoint = src / "SR2000" / state["best_file"]
    model = tf.keras.models.load_model(checkpoint, compile=False)
    last = model.layers[-1]
    assert last.activation.__name__ == "softmax"
    last.activation = tf.keras.activations.linear
    predict = tf.function(lambda x: model(x, training=False),
                          input_signature=[tf.TensorSpec([None, model.input_shape[-1]], tf.float32)])
    summary = []
    for i in ((6, 8) if gen7 else range(len(TRIALS))):
        params = TRIALS[i]
        folder = out / f"P{i}"
        folder.mkdir(exist_ok=True)
        result = folder / "samples.json"
        if not result.exists():
            print("Starting", name, i, params, flush=True)
            rng = [np.random.default_rng([SEED, j]) for j in range(100)]
            ctx = [SplitContext(*basis) for _ in rng]
            sequences = [[] for _ in rng]
            active = list(range(100))
            predict(np.stack([c.row() for c in ctx])).numpy()
            selection = 0.0
            draws = 0
            start = time.perf_counter()
            for step in range(LIMIT):
                logits = predict(np.stack([ctx[j].row() for j in active])).numpy()
                pending = []
                for j, z in zip(active, logits):
                    clock = time.perf_counter()
                    ids, weights = distribution(z, sequences[j], params)
                    token = int(rng[j].choice(ids, p=weights))
                    if token != codec.eos_id():
                        sequences[j].append(token)
                        ctx[j].add(token)
                        pending.append(j)
                active = pending
                if step % 500 == 0:
                    print(i, step, len(active), flush=True)
                if not active:
                    break
            elapsed = time.perf_counter() - start
            timing = dict(seconds=elapsed, tokens_s=sum(map(len, sequences))/elapsed,
                          selection_us=selection*1e6/draws)
            nl = codec.piece_to_id("<n>")
            rows = [dict(tokens=len(s), eos=len(s) < LIMIT,
                         text=codec.decode([nl, *s])[3:].replace("<n>", "\n"))
                    for s in sequences]
            (folder / "generated.txt").write_text("\n\n".join(
                f"SAMPLE{j}: {r['text']}" for j, r in enumerate(rows, 1)))
            tmp = result.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(seed=SEED, params=params, samples=rows, timing=timing), ensure_ascii=False))
            tmp.replace(result)
        data = json.loads(result.read_text())
        assert tuple(data["params"]) == params and len(data["samples"]) == 100
        summary.append(evaluate(data["samples"], folder.name))
        summary[-1].update(data.get("timing", {}))
        print(summary[-1], flush=True)
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    assert sys.argv[1] in ("P5-A", "G6-RATIO6")
    main(sys.argv[1])
