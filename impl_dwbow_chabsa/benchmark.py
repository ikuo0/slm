"""Five-fold evaluation on document-disjoint chABSA splits."""
import argparse
import csv
import math
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np

from features import WINDOW, examples, prepare, read, save
from run import ROOT, PARTS, batches, train

WARMUP = 10
METRICS = ("accuracy", "top5", "top10", "mean_probability", "mrr", "nll")


def folds(keys):
    if len(keys) < 5:
        raise ValueError("5文書以上必要です")
    shuffled = np.random.default_rng(42).permutation(list(keys))
    parts = [part.tolist() for part in np.array_split(shuffled, 5)]
    result = {}
    for i, test in enumerate(parts):
        pool = list(chain.from_iterable(parts[i+1:] + parts[:i]))
        n = max(1, round(len(keys) / 10))
        result[f"fold_{i+1:02}"] = dict(train=pool[n:], val=pool[:n], test=test)
    return result


def indices(keys, offsets):
    return np.concatenate([np.arange(*offsets[key]) for key in keys])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def predict(model, data, keys, offsets):
    locations = ((key, pos, end-start-1) for key in keys
                 for start, end in [offsets[key]] for pos in range(end-start))
    for i in range(len(data)):
        x, y = data[i]
        p = np.asarray(model(x, training=False))
        if not np.isfinite(p).all():
            raise ValueError("予測確率に非有限値が含まれています")
        # Stable descending order, smaller token ID first for ties.
        probs = p[np.arange(len(y)), y]
        ranks = 1 + (p > probs[:, None]).sum(1)
        ranks += ((p == probs[:, None]) & (np.arange(p.shape[1]) < y[:, None])).sum(1)
        for target, best, prob, rank in zip(y, p.argmax(1), probs, ranks):
            key, pos, length = next(locations)
            yield dict(document_id=key, position=pos, relative_position=pos/max(length, 1),
                       target_id=int(target), predicted_id=int(best), target_probability=float(prob),
                       target_rank=int(rank), loss=-math.log(max(float(prob), 1e-30)))


def summarize(rows):
    sums = defaultdict(lambda: np.zeros(1 + len(METRICS)))
    for row in rows:
        pos, rank = int(row["position"]), int(row["target_rank"])
        values = np.array([1, rank == 1, rank <= 5, rank <= 10,
                           float(row["target_probability"]), 1/rank, float(row["loss"])])
        sums["all", 0] += values
        if pos >= WARMUP:
            sums["main", WARMUP] += values
        sums["position", pos] += values
        sums["percent", min(9, int(10 * float(row["relative_position"]))) * 10] += values
        bucket = min(1024, 1 << (pos.bit_length() - 1)) if pos >= 8 else 0
        sums["interval", bucket] += values
    result = []
    for (group, start), totals in sorted(sums.items()):
        metrics = dict(zip(METRICS, (totals[1:] / totals[0]).tolist()))
        result.append(dict(group=group, start=start, count=int(totals[0]), **metrics,
                           perplexity=math.exp(metrics["nll"])))
    return result


def generation(model, codec, documents, meta, mode, folder, limit, encode_batch=None):
    prompts = {k: ids[:len(ids)//2] for k, ids in documents.items()}
    suffixes = {k: [] for k in prompts}
    active = list(prompts)
    ended = set()
    for _ in range(limit):
        if not active:
            break
        if encode_batch is not None:
            inputs = encode_batch([prompts[k] + suffixes[k] for k in active])
        else:
            batch = []
            for k in active:
                prefix = prompts[k] + suffixes[k]
                if mode == "recent":
                    prefix = prefix[-WINDOW:]
                a, b, _ = next(examples(prefix + [meta["eos"]], meta["vocab"],
                                        meta["bos"], start=len(prefix)))
                features = {"recent": a, "history": b}
                batch.append(np.concatenate([features[part] for part in PARTS[mode]]))
            inputs = np.asarray(batch, dtype=meta["dtype"])
        best = np.asarray(model(inputs, training=False)).argmax(1)
        for k, token in zip(active, best):
            if token == meta["eos"]:
                ended.add(k)
            else:
                suffixes[k].append(int(token))
        active = [k for k in active if k not in ended]

    def line(text):
        return " | ".join(text.replace("<n>", "\n").splitlines())

    originals = read(folder.parent / "shared/texts.json")
    stats = []
    with (folder / "generation.txt").open("w", encoding="utf-8") as out:
        for k, ids in documents.items():
            tail = suffixes[k]
            ref = len(ids) - len(prompts[k])
            stats.append(dict(document_id=k, prompt=len(prompts[k]), generated=len(tail),
                              eos=int(k in ended), length_ratio=len(tail)/max(ref, 1)))
            print(f"[{folder.name}] {k} prompt={len(prompts[k])} generated={len(tail)}", file=out)
            print(line(originals[k]), "-" * 80, line(codec.decode(prompts[k] + tail)),
                  "", sep="\n", file=out)
    write_csv(folder / "generation.csv", stats)
    save(folder / "generation.json", dict(limit=limit, documents=len(stats),
         eos_rate=len(ended)/len(stats), mean_length_ratio=float(np.mean([s["length_ratio"] for s in stats]))))


def evaluate(root, fold, split, limit, encode_batch=None):
    import sentencepiece as sp
    from tensorflow import keras

    keras.backend.clear_session()
    folder = root / fold
    shared = root / "shared"
    config = read(folder / "config.json")
    meta = read(shared / "metadata.json")
    offsets = read(shared / "all/offsets.json")
    keys = split["test"]
    data = batches(keras, shared, "test", config["mode"], config["batch"], meta,
                   indices(keys, offsets))
    model = keras.models.load_model(folder / "best.keras", compile=False)
    predictions = folder / "predictions.csv"
    write_csv(predictions, predict(model, data, keys, offsets))
    report(folder, csv_rows(predictions))
    docs = {k: data.y[offsets[k][0]:offsets[k][1]-1].tolist() for k in keys}
    codec = sp.SentencePieceProcessor(model_file=str(shared / "tokenizer.model"))
    generation(model, codec, docs, meta, config["mode"], folder, limit, encode_batch)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def report(folder, rows, aggregate=False):
    groups = summarize(rows)
    write_csv(folder / ("position_summary.csv" if aggregate else "position_metrics.csv"), groups)
    result = {g["group"]: g for g in groups if g["group"] in ("main", "all")}
    save(folder / ("oof.json" if aggregate else "metrics.json"), result)
    return result


def aggregate(root, splits):
    paths = [root / fold for fold in splits]
    oof = report(root, chain.from_iterable(csv_rows(p / "predictions.csv") for p in paths), True)
    results = [dict(fold=p.name, **read(p / "metrics.json")["main"]) for p in paths]
    summary = results.copy()
    for name, fn in (("mean", np.mean), ("std", np.std)):
        values = {k: float(fn([row[k] for row in results])) for k in (*METRICS, "perplexity")}
        summary.append(dict(fold=name, group="main", start=WARMUP, count="", **values))
    summary.append(dict(fold="OOF", **oof["main"]))
    write_csv(root / "summary.csv", summary)
    with (root / "generation_all.txt").open("w", encoding="utf-8") as out:
        for p in paths:
            out.write((p / "generation.txt").read_text(encoding="utf-8") + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "evaluate", "summary"])
    parser.add_argument("--root", type=Path, default=ROOT / "_data/kfold")
    parser.add_argument("--db", type=Path, default=ROOT.parent / "_data/impl_preprocessing/texts.sqlite3")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--mode", choices=("both", "recent"), default="both", help="学習時の入力特徴")
    parser.add_argument("--hidden", type=int, help="学習時の各隠れ層のユニット数（既定256）")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=1024, help="最大生成ステップ数")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    if args.hidden is not None and (args.stage != "train" or args.hidden < 1):
        parser.error("--hidden は train で正整数を指定してください")
    if min(args.epochs, args.batch, args.limit) < 1:
        parser.error("epochs, batch, limit は正整数です")
    args.data = args.root / "shared"
    if args.stage == "prepare":
        prepare(args.db, args.data, dtype=args.dtype, all_documents=True)
        save(args.data / "folds.json", folds(read(args.data / "all/offsets.json")))
        return
    splits = read(args.data / "folds.json")
    if args.stage == "summary":
        aggregate(args.root, splits)
        return
    for fold, split in splits.items():
        if args.fold and fold != f"fold_{args.fold:02}":
            continue
        args.run = args.root / fold
        if args.stage == "train":
            offsets = read(args.data / "all/offsets.json")
            train(args, fold=fold, hidden=args.hidden or 256,
                  indices={n: indices(split[n], offsets) for n in ("train", "val")})
        else:
            evaluate(args.root, fold, split, args.limit)
    if args.stage == "evaluate" and args.fold is None:
        aggregate(args.root, splits)


if __name__ == "__main__":
    main()
