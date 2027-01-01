"""Stable signature tables and causal DWBoW windows."""

from itertools import combinations

import numpy as np
from scipy import sparse

# width, dedicated body tokens, radius, pattern
CASES = {
    "REF": (24576, 24574, 0, "identity"),
    "P4": (4000, 250, 3, "positive"),
    "S4-24": (4000, 24, 3, "signed"),
    "S4-10pct": (4000, 2456, 3, "signed"),
    "S4-2994": (2994, 250, 3, "signed"),
}
for size in (1, 2, 4):
    CASES[f"H{size}"] = (size * 1000, 250, 0, "hash")
    CASES[f"S{size}"] = (size * 1000, 250, 4 if size == 1 else 3, "signed")


def patterns(radius, kind):
    if kind == "positive":
        rows = [
            [1, 3, 2, 4, 1, 2],
            [4, 1, 3, 2, 3, 1],
            [2, 4, 1, 3, 2, 4],
            [3, 2, 4, 1, 4, 3],
        ]
        return np.array(rows + [r[::-1] for r in rows[:3]]) / 10
    signs = []
    if radius == 3:
        signs = ["+-+-+-", "-++-+-", "++--+-", "---+++"]
    others = {
        "".join("+" if k in plus else "-" for k in range(2 * radius))
        for plus in combinations(range(2 * radius), radius)
    }
    signs += sorted(others - set(signs), reverse=True)  # '-' before '+'
    return np.array([[0.2 if c == "+" else -0.2 for c in s] for s in signs])


def make_basis(name, ranking, perm, bos, eos):
    width, h, radius, kind = CASES[name]
    v = len(perm)
    if kind == "identity":
        return sparse.eye(v, format="csr"), np.arange(v)
    dedicated = np.r_[bos, eos, ranking[:h]]
    start = len(dedicated)
    m = width - start
    rest = perm[~np.isin(perm, dedicated)]
    i = np.arange(len(rest))
    centers = np.empty(v, np.int32)
    centers[dedicated] = np.arange(start)
    centers[rest] = start + i % m
    matrix = sparse.csr_matrix((np.ones(v), (np.arange(v), centers)), shape=(v, width))
    if radius:
        table = patterns(radius, kind)
        if m <= 2 * radius or len(table) * m < len(rest):
            raise ValueError("insufficient signature capacity")
        offsets = np.r_[-radius:0, 1 : radius + 1]
        cols = start + (i[:, None] + offsets) % m
        matrix += sparse.csr_matrix(
            (table[i // m].ravel(), (np.repeat(rest, len(offsets)), cols.ravel())),
            shape=matrix.shape,
        )
    return matrix, centers


def recent(windows, basis):
    """Oldest first. Combine occurrences before projecting into shared columns."""
    n = len(windows)
    weights = np.tile(1 / np.arange(32, 0, -1), n)
    bow = sparse.csr_matrix(
        (weights, windows.ravel(), np.arange(n + 1) * 32), shape=(n, basis.shape[0])
    )
    bow.sum_duplicates()
    result = (bow @ basis).astype(np.float32)
    result.eliminate_zeros()
    return result
