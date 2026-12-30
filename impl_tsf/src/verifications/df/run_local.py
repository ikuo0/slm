"""Apply the DF14–29 retrieval protocol to occurrence-level SD+T."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import product
import numpy as np
from engine import SPLITS, sections, normalize, search, metrics
from prepare import BASE, SRC, MODES, write_csv, unit
from run import load, save
from run_02 import pairs, DEST as OLD
from report import read

REFIT = os.environ.get("DF_REFIT") == "1"
DEST = BASE / ("df_local_refit" if REFIT else "df_local")
PARTS = sorted({part for pair in SPLITS.values() for part in pair})


def local(ids, base):
    x = np.pad(base[ids], ((2, 2), (0, 0)))
    l = (x[:-4] + 2 * x[1:-3]) / 3
    r = (2 * x[3:-1] + x[4:]) / 3
    return np.column_stack((x[2:-2], (l + r) / 2, (r - l) / 2))


def pool(x, idf, centers, delta):
    sim = unit(x) @ centers.T
    hard = sim.argmax(1)
    sim -= sim.max(1, keepdims=True)
    sim *= np.log(10.0) / delta
    np.exp(sim, out=sim)
    values = np.column_stack((x, x * idf[:, None]))
    sums = np.zeros((len(centers), 18))
    np.add.at(sums, hard, values)
    return sums, sim.T @ values


def build(job):
    mode, part, k = job
    corpus = load(OLD / "splits" / f"{mode}.npz")
    seq = sections(corpus, part)
    keys = json.loads((OLD / "splits/keys.json").read_text())
    base = np.load(SRC / "A05.table.npy")[:, :3].astype(float)
    model = load((DEST if REFIT else OLD) / f"models/k{k}.npz")
    idf = np.load(OLD / "models/idf.npy")
    folder = DEST / mode / part
    folder.mkdir(parents=True, exist_ok=True)
    out = np.empty((2, len(seq), k, 18))
    for i, s in enumerate(seq):
        out[:, i] = pool(local(s, base), idf[s], model["centers"], model["delta"])
    for a, label in enumerate(("Hard", "Soft")):
        for w in (0, 1):
            f = out[a, :, :, 9 * w : 9 * w + 9].reshape(len(seq), -1).copy()
            normalize(f, keys)
            np.save(folder / f"{label}-{k}-{w}.npy", f)
    print("built", job, flush=True)


def trial(pair):
    row = pair[0]
    mode, v = row["mode"], row["split"]
    keys = json.loads((OLD / "splits/keys.json").read_text())
    cfg = json.loads((OLD / "config.json").read_text())
    corpus = load(OLD / "splits" / f"{mode}.npz")

    def get(part):
        seq = sections(corpus, part)
        file = "-".join(row[k] for k in ("assignment", "k", "idf"))
        x = np.load(DEST / mode / part / (file + ".npy"))
        length = np.log1p(list(map(len, seq)))
        length[~x.any(axis=1)] = 0
        return seq, x, length

    left, right = SPLITS[v]
    qs, x, l = get(left)
    ds, y, m = (qs, x, l) if left == right else get(right)
    rows = []
    for length, condition in enumerate(pair):
        q = np.column_stack((x, l)) if length else x.copy()
        d = q if x is y else (np.column_stack((y, m)) if length else y.copy())
        assert q.shape == (len(keys), int(condition["dim"]))
        results = list(search(q, d, keys))
        if v == "V01":
            assert all(r["higher"] == 0 and abs(r["score"] - 1) < 1e-5 for r in results)
        save(
            DEST / mode / v / condition["method"], keys, results, cfg["samples"], qs, ds
        )
        rows.append(dict(**condition, n=len(keys), **metrics(results)))
        print(condition["condition"], rows[-1]["mrr"], flush=True)
    return rows


def fit(k):
    # Preserve equal weight per observed ID without averaging its contexts.
    from prepare import spherical, soft_weights, SEED

    corpus = load(OLD / "splits/Raw.npz")
    base = np.load(SRC / "A05.table.npy")[:, :3].astype(float)
    ids = corpus["ids"]
    order = np.random.default_rng(SEED).permutation(len(ids))
    _, first = np.unique(ids[order], return_index=True)
    pos = order[first]
    features = np.concatenate([local(s, base) for s in sections(corpus, "full")])
    x = unit(features[pos])
    centers, steps = spherical(x, k)
    _, delta = soft_weights(x @ centers.T, np.ones(len(x), bool))
    (DEST / "models").mkdir(parents=True, exist_ok=True)
    np.savez(
        DEST / f"models/k{k}.npz",
        centers=centers,
        delta=delta,
        steps=steps,
        positions=pos,
    )
    print("fit", k, len(x), steps, delta, flush=True)


def main():
    jobs = pairs()
    jobs.sort(key=lambda p: p[0]["split"] != "V04")
    with ProcessPoolExecutor(10) as executor:
        if REFIT:
            list(executor.map(fit, (64, 128)))
        list(executor.map(build, product(MODES, PARTS, (64, 128))))
        rows = [r for group in executor.map(trial, jobs) for r in group]
    previous = {r["condition"]: r for r in read(OLD / "summary.csv")}
    assert {r["condition"] for r in rows} == previous.keys() and len(rows) == 192
    for row in rows:
        old = previous[row["condition"]]
        for key in ("mrr", "top1", "top10", "median_rank"):
            row["fixed_" + key] = float(old[key])
            row["diff_" + key] = row[key] - float(old[key])
    write_csv(DEST / "summary.csv", rows)


if __name__ == "__main__":
    main()
