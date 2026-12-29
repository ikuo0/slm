"""Reverse angular deltas and unweighted counts over the same context."""
import json
import shutil
import numpy as np


def spiral(counts):
    order = np.argsort(-counts, kind="stable")
    rank = np.argsort(order)
    angle = rank * np.pi * (3 - np.sqrt(5))
    return np.sqrt(rank[:, None] + 1) * np.column_stack((np.cos(angle), np.sin(angle)))


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.divide(x, norms, out=x, where=norms > 0)


def encode(rows, xy, gap):
    # Newest first. -1 marks unused positions beyond the available prefix.
    batch, n = rows.shape
    valid = rows >= 0
    bow = np.zeros((batch, len(xy)), dtype=np.float32)
    i, j = np.nonzero(valid)
    np.add.at(bow, (i, rows[i, j]), 1)
    normalize(bow)
    points = np.zeros((batch, n + 1, 2))
    points[:, 1:] = xy[rows]
    delta = np.zeros((batch, n, gap, 2), dtype=np.float32)
    for k in range(1, min(gap + 1, n)):
        u = points[:, k:] - points[:, :-k]
        length = np.linalg.norm(u, axis=2, keepdims=True)
        np.divide(u, length, out=u, where=length > 0)
        x, y = u.transpose(2, 0, 1)
        out = delta[:, :n-k, k-1]
        out[:, :, 0] = x[:, :-1]*y[:, 1:] - y[:, :-1]*x[:, 1:]
        out[:, :, 1] = np.einsum("ijk,ijk->ij", u[:, :-1], u[:, 1:])
        out[~valid[:, k:]] = 0
    tad = delta.reshape(batch, -1)
    normalize(tad)
    return bow, tad


def windows(ids, meta):
    n = meta["window"]
    bos = min(32, n)
    padded = np.concatenate((np.full(n-bos, -1), np.full(bos, meta["bos"]), ids))
    return np.lib.stride_tricks.sliding_window_view(padded, n)[:, ::-1]


def prepare(source, root, window, gap):
    meta = json.loads((source / "metadata.json").read_text())
    y = np.load(source / "all/targets.npy")
    offsets = json.loads((source / "all/offsets.json").read_text())
    if not 1 <= gap < window:
        raise ValueError("距離は1以上、窓幅未満にしてください")
    root.mkdir(parents=True, exist_ok=False)
    folder = root / "all"
    folder.mkdir()
    for name in ("all/targets.npy", "all/offsets.json", "folds.json", "texts.json", "tokenizer.model"):
        shutil.copyfile(source / name, root / name)
    counts = np.bincount(y, minlength=meta["vocab"])
    counts[meta["eos"]] = 0
    xy = spiral(counts)
    np.save(root / "xy.npy", xy)
    widths = dict(bow=len(xy), tad=window*gap*2)
    meta = dict(vocab=len(xy), bos=meta["bos"], eos=meta["eos"], splits=meta["splits"],
                window=window, gap=gap, dtype="float16", widths=widths, reverse=True,
                source=str(source.resolve()), bos_padding=min(32, window))
    arrays = [np.lib.format.open_memmap(folder / (key + ".npy"), "w+", "f2", (len(y), width))
              for key, width in widths.items()]
    for start, end in offsets.values():
        if y[end-1] != meta["eos"]:
            raise ValueError("文書境界に EOS がありません")
        rows = windows(y[start:end-1], meta)
        for i in range(0, len(rows), 512):
            parts = encode(rows[i:i+512], xy, gap)
            for dest, part in zip(arrays, parts):
                dest[start+i:start+i+len(part)] = part
    for dest in arrays:
        dest.flush()
    (root / "metadata.json").write_text(json.dumps(meta, indent=2))


def generator(shared):
    xy = np.load(shared / "xy.npy")
    meta = json.loads((shared / "metadata.json").read_text())

    def batch(prefixes):
        rows = np.stack([windows(np.asarray(p[-meta["window"]:], dtype=int), meta)[-1]
                         for p in prefixes])
        return np.concatenate(encode(rows, xy, meta["gap"]), axis=1).astype(meta["dtype"])

    return batch
