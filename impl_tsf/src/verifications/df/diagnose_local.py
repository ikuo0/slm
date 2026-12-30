"""Compare first occurrences of shared IDs across V04 halves for DF28."""

import numpy as np
from engine import sections
from prepare import BASE, SRC, unit, write_csv
from run import load
from run_local import OLD, local


def shared():
    corpus = load(OLD / "splits/Clean.npz")
    base = np.load(SRC / "A05.table.npy")[:, :3].astype(float)
    values = []
    for a, b in zip(sections(corpus, "half"), sections(corpus, "tail")):
        ids, j, k = np.intersect1d(a, b, return_indices=True)
        values.append((ids, local(a, base)[j], local(b, base)[k]))
    return tuple(np.concatenate(v) for v in zip(*values))


def memberships(x, model):
    s = unit(x) @ model["centers"].T
    return unit(10 ** ((s - s.max(1, keepdims=True)) / model["delta"]))


def main():
    ids, a, b = shared()
    idf = np.load(OLD / "models/idf.npy")[ids]
    cos = (unit(a) * unit(b)).sum(1)
    for name in ("df_local", "df_local_refit"):
        model = load((OLD if name == "df_local" else BASE / name) / "models/k128.npz")
        agreement = []
        weights = []
        for i in range(0, len(ids), 4096):
            p, q = [memberships(x[i : i + 4096], model) for x in (a, b)]
            agreement.extend(p.argmax(1) == q.argmax(1))
            weights.extend((p * q).sum(1))
        rows = []
        for label, mask in (
            ("all", idf > 0),
            ("upper_quartile", idf >= np.quantile(idf, 0.75)),
        ):
            rows.append(
                dict(
                    group=label,
                    n=mask.sum(),
                    min_idf=idf[mask].min(),
                    cos=cos[mask].mean(),
                    same_cluster=np.mean(np.array(agreement)[mask]),
                    contribution_cos=np.mean((cos * weights)[mask]),
                )
            )
        print(name, rows)
        write_csv(BASE / name / "shared.csv", rows)


if __name__ == "__main__":
    main()
