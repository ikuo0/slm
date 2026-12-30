import numpy as np


def scores(features, query, offsets, block=65536):
    """Exact concatenated cosine, retaining only one scalar per start."""
    length = len(query)
    norm = np.linalg.norm(query)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid query norm")
    result = np.full(len(features), -np.inf)
    for start in range(0, len(features)-length+1, block):
        n = min(block, len(features)-length+1-start)
        x = features[start:start+n+length-1].astype(np.float64)
        dots = x @ query.T
        dot = sum(dots[i:i+n, i] for i in range(length))
        squares = np.einsum("ij,ij->i", x, x)
        lengths = np.sqrt(np.convolve(squares, np.ones(length), mode="valid"))
        with np.errstate(invalid="ignore", divide="ignore"):
            result[start:start+n] = dot / (norm * lengths)
    for end in offsets[1:]:
        result[max(0, end-length+1):end] = -np.inf
    bad = np.flatnonzero(~np.isfinite(result) & (result != -np.inf))
    if len(bad):
        raise ValueError(f"{len(bad)} invalid windows at {bad.tolist()}")
    return result.round(10)


def top(values, k, origin):
    valid = np.isfinite(values)
    n = min(k, np.count_nonzero(valid))
    if not n:
        return []
    cutoff = np.partition(values, -n)[-n]
    candidates = np.flatnonzero(values >= cutoff)
    order = np.lexsort((candidates, candidates != origin, -values[candidates]))
    return candidates[order[:n]].tolist()


def rank(values, ids, origin, length):
    same = np.ones(len(ids)-length+1, dtype=bool)
    for i, token in enumerate(ids[origin:origin+length]):
        same &= ids[i:i+len(same)] == token
    duplicate = np.zeros(len(ids), bool)
    duplicate[:len(same)] = same
    ties = values == values[origin]
    raw = top(values, 10, origin)
    stats = dict(self_score=values[origin], self_rank=raw.index(origin)+1 if origin in raw else 0,
                 same_ties=int((ties & duplicate).sum())-1,
                 other_ties=int((ties & ~duplicate).sum()))
    filtered = values.copy()
    filtered[duplicate] = -np.inf
    filtered[max(0, origin-length+1):origin+length] = -np.inf
    review = top(filtered, 9, origin)
    valid = np.flatnonzero(np.isfinite(filtered))
    random = np.random.default_rng(42).choice(valid, min(len(valid), 1000), replace=False)
    stats["random_median"] = np.median(values[random]) if len(random) else ""
    return raw, review, stats
