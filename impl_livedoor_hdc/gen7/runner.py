"""Portable Gen7 entry point. Each training and generation stage is a fresh process."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from libs.features.columns import load_features
from libs.features.gen7 import WIDTHS, prepare

ROOT = Path(os.environ["GEN7_ROOT"]).resolve()


def inputs(name, split):
    shared = ROOT / "shared" / split
    return [shared / "recent.npz", ROOT / name / split / "tfidf.npz",
            shared / "ratio6.npy"], shared / "y.npy"


def validation(name, folder):
    import tensorflow as tf
    paths, labels = inputs(name, "valid")
    x = load_features(paths)
    y = np.load(labels)
    if len(y) != x.shape[0] or x.shape[1] != 24582 + WIDTHS[name]:
        raise ValueError("検証データの形状が一致しません")

    def measure(net, epoch, state, metrics):
        start = time.monotonic()
        total = correct = 0
        for i in range(0, len(y), 512):
            sl = slice(i, i + 512)
            pred = net(x[sl].toarray(), training=False)
            losses = tf.keras.losses.sparse_categorical_crossentropy(y[sl], pred)
            total += float(tf.reduce_sum(losses))
            correct += int(np.sum(tf.argmax(pred, axis=1).numpy() == y[sl]))
        loss = total / len(y)
        if not math.isfinite(loss):
            raise FloatingPointError("non-finite validation loss")
        acc = correct / len(y)
        metrics.update(val_loss=loss, val_accuracy=acc, val_ppl=math.exp(loss),
                       train_ppl=math.exp(metrics["loss"]), gap_pp=100*(metrics["accuracy"]-acc),
                       valid_seconds=time.monotonic()-start)
        if loss < state.get("best_loss", math.inf):
            # Alternate slots so interruption cannot overwrite the last committed best.
            dest = "best1.keras" if state.get("best_file") == "best0.keras" else "best0.keras"
            net.save(folder / dest)
            state.update(best_loss=loss, best_epoch=epoch, best_file=dest)
        print("Validation", epoch, metrics, "best epoch", state["best_epoch"], flush=True)
    return measure


def train(name):
    from libs import model
    from pipelines.common import configure_gpu
    import tensorflow as tf
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow GPU unavailable")
    configure_gpu(int(os.environ.get("GPU_MIB", 7168)))
    folder = ROOT / name / "SR2000"
    folder.mkdir(exist_ok=True)
    meta = folder / "metadata.json"
    features, labels = inputs(name, "train")
    state = model.train(features, labels, ROOT / "shared/tokenizer.model",
                        folder / "model.keras", meta, epochs=30, resume=meta.exists(),
                        hidden_param=[(1024, "relu")]*2, batch_size=4096,
                        patience=31, min_delta=0.0001,
                        learn_options=model.parse_learn_options("Orthogonal"),
                        epoch_end=validation(name, folder))
    if len(state["history"]) != 30:
        raise RuntimeError("incomplete training")
    other = "best0.keras" if state["best_file"] == "best1.keras" else "best1.keras"
    (folder / other).unlink(missing_ok=True)


def summarize():
    training, sampling = [], []
    for name in WIDTHS:
        folder = ROOT / name
        state = json.loads((folder / "SR2000/metadata.json").read_text())
        history = state["history"]
        row = dict(model=name, best_epoch=state["best_epoch"], best_file=state["best_file"],
                   seconds_2_30=np.mean([m["train_seconds"] for m in history[1:]]))
        for key, epoch in (("best", state["best_epoch"]), ("10",10), ("20",20), ("30",30)):
            row.update({f"{key}_{k}": v for k,v in history[epoch-1].items()})
        training.append(row)
        with (folder / "summary.csv").open() as f:
            sampling.extend(dict(model=name, **r) for r in csv.DictReader(f))
    for label, rows in (("training", training), ("sampling", sampling)):
        with (ROOT / f"{label}_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare","train","sample","summarize"])
    parser.add_argument("name", nargs="?", choices=list(WIDTHS))
    args = parser.parse_args()
    if args.stage == "prepare":
        if not (ROOT / "READY").exists():
            temp = ROOT / "building"
            temp.mkdir(parents=True, exist_ok=True)
            # New directory per attempt. Never reuse partially written data.
            import tempfile
            work = Path(tempfile.mkdtemp(dir=temp))
            prepare(Path(os.environ["GEN7_DB"]), work)
            for item in work.iterdir():
                item.rename(ROOT / item.name)
            work.rmdir()
            (ROOT / "READY").touch()
    elif args.stage == "train":
        train(args.name)
    elif args.stage == "sample":
        from experiment_scripts.sampling.run import main
        main(args.name, gen7=ROOT)
    else:
        summarize()
