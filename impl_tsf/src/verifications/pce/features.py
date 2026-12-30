"""Token features. Never construct windows across document boundaries."""
import numpy as np


def basis(size, seed=42):
    side = int(np.ceil(np.cbrt(size)))
    grid = np.indices((side,) * 3).reshape(3, -1).T
    return np.random.default_rng(seed).permutation(np.linspace(-1, 1, side)[grid])[:size]


def context(x, left):
    a, b, c, d = [v for i, v in enumerate(x) if i != left]
    yield "PWS", (a + 2*b + 3*c + 4*d) / 10
    l, r = (a + 2*b) / 3, (2*c + d) / 3
    yield "SD", np.column_stack(((l+r)/2, (r-l)/2))
    pairs = sum(u[:, :, None] * v[:, None, :] for u, v in zip(x, x[1:]))
    yield "AOP", pairs.reshape(len(a), -1) / 4


def tables(ids, offsets, tbe):
    yield "TBE3", tbe
    for left in (4, 2):
        sums = {}
        counts = np.bincount(ids, minlength=len(tbe)).clip(min=1)
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            target = ids[lo:hi]
            padded = np.pad(tbe[target], ((left, 4-left), (0, 0)))
            for method, h in context([padded[i:i+len(target)] for i in range(5)], left):
                if method not in sums:
                    sums[method] = np.zeros((len(tbe), h.shape[1]))
                np.add.at(sums[method], target, h)
        for method, total in sums.items():
            yield f"TBE3-PCE({left},{4-left})-{method}", np.column_stack(
                (tbe, total / counts[:, None]))
