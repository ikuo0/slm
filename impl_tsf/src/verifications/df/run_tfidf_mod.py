"""DF31: cyclic folding of the full TF-IDF vector into 12-column blocks."""

from run_tfidf2048 import trial, DEST as TOP
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import numpy as np
from engine import SPLITS
from prepare import OUT, MODES, write_csv
from report import read

DEST = OUT.with_name("df_tfidf_mod")
BLOCK = 12


def mapping(vocab):
    blocks = (vocab + BLOCK**2 - 1) // BLOCK**2
    group, slot = np.divmod(np.arange(vocab), BLOCK)
    return group % blocks * BLOCK + slot


def encode(seq, columns, idf):
    width = int(columns.max()) + 1
    return np.stack(
        [np.bincount(columns[s], weights=idf[s], minlength=width) for s in seq]
    )


def main():
    DEST.mkdir(exist_ok=True)
    idf = np.load(OUT / "models/idf.npy")
    columns = mapping(len(idf))
    width = int(columns.max()) + 1
    np.save(DEST / "columns.npy", columns)
    write_csv(
        DEST / "mapping.csv",
        [dict(token_id=i, column=c, idf=idf[i]) for i, c in enumerate(columns)],
    )
    task = partial(
        trial,
        dest=DEST,
        method="DF31",
        width=width,
        encoder=encode,
        mapping="columns.npy",
    )
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(task, product(MODES, SPLITS)))
    previous = {(r["mode"], r["split"]): r for r in read(TOP / "summary.csv")}
    for row in rows:
        old = previous[row["mode"], row["split"]]
        for key in ("mrr", "top1", "top5", "top10", "median_rank"):
            row["selected_" + key] = float(old[key])
    write_csv(DEST / "summary.csv", rows)


if __name__ == "__main__":
    main()
