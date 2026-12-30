"""DF30: one shared vocabulary ranked by total Raw TF-IDF."""

from run import load, save
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import sentencepiece as sp
from scipy import sparse
from engine import SPLITS, counts, metrics, sections, search
from prepare import OUT, SRC, MODES, write_csv
from report import read

DEST = OUT.with_name("df_tfidf2048")
WIDTH = 2048


def select(ids, idf):
    freq = np.bincount(ids, minlength=len(idf))
    scores = freq * idf
    order = np.argsort(-scores, kind="stable")[:WIDTH]
    assert len(order) == WIDTH and scores[order[-1]] > 0
    return order, freq, scores


def encode(seq, order, idf):
    tf = counts(seq, len(idf))[:, order]
    tf.data *= idf[order[tf.indices]]
    return tf.toarray()


def trial(
    job, *, dest=DEST, method="DF30", width=WIDTH, encoder=encode, mapping="ids.npy"
):
    mode, split = job
    corpus = load(OUT / "splits" / f"{mode}.npz")
    keys = json.loads((OUT / "splits/keys.json").read_text())
    samples = json.loads((OUT / "config.json").read_text())["samples"]
    order = np.load(dest / mapping)
    idf = np.load(OUT / "models/idf.npy")
    left, right = SPLITS[split]
    qs = sections(corpus, left)
    ds = qs if left == right else sections(corpus, right)
    q = encoder(qs, order, idf)
    d = q if ds is qs else encoder(ds, order, idf)
    assert q.shape == d.shape == (len(keys), width)
    results = list(search(q, d, keys))
    if split == "V01":
        assert all(r["higher"] == 0 and abs(r["score"] - 1) < 1e-5 for r in results)
        sparse.save_npz(dest / f"{mode}_full.npz", sparse.csr_matrix(q))
    save(dest / mode / split / method, keys, results, samples, qs, ds)
    old = next(
        r for r in read(OUT / "summary.csv") if r["condition"] == f"{mode}-{split}-DF02"
    )
    row = dict(
        condition=f"{mode}-{split}-{method}",
        mode=mode,
        split=split,
        dim=width,
        n=len(keys),
        **metrics(results),
    )
    for key in ("mrr", "top1", "top5", "top10", "median_rank"):
        row["full_" + key] = float(old[key])
    print(row["condition"], row["mrr"], row["invalid"], flush=True)
    return row


def main():
    DEST.mkdir(exist_ok=True)
    idf = np.load(OUT / "models/idf.npy")
    ids = load(OUT / "splits/Raw.npz")["ids"]
    order, freq, scores = select(ids, idf)
    np.save(DEST / "ids.npy", order)
    tok = sp.SentencePieceProcessor(model_file=str(SRC / "tokenizer.model"))
    write_csv(
        DEST / "vocabulary.csv",
        [
            dict(
                column=i,
                token_id=j,
                piece=tok.id_to_piece(int(j)),
                tf=freq[j],
                idf=idf[j],
                total=scores[j],
            )
            for i, j in enumerate(order)
        ],
    )
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(trial, product(MODES, SPLITS)))
    write_csv(DEST / "summary.csv", rows)


if __name__ == "__main__":
    main()
