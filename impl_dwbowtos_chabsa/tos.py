"""Fixed token symbols with right-weighted pair pooling."""
import json
import shutil

import numpy as np

WINDOW = 1024
LEVELS = {1024: (512, 256, 128), 256: (128, 64)}
WIDTH = sum(LEVELS[WINDOW])
SEED = 42


def symbol_basis(vocab):
    return np.random.default_rng(SEED).permutation(2 ** (np.arange(vocab) % 8))


def pool(x):
    return (x[..., ::2] + 2 * x[..., 1::2]) / 3


def encode(symbols):
    x = np.asarray(symbols, dtype=np.float32) / 128
    levels = []
    for _ in LEVELS[x.shape[-1]]:
        x = pool(x)
        levels.append(x)
    return np.concatenate(levels, axis=-1)


def windows(ids, basis, window=WINDOW, padding=0.0):
    # Include the state for EOS prediction. Do not put EOS in the context.
    values = np.pad(basis[ids].astype(np.float32), (window, 0), constant_values=padding * 128)
    return np.lib.stride_tricks.sliding_window_view(values, window)


def prepare(source, root, *, recent_only=False, scale=1.0, window=WINDOW, padding=0.0):
    if not -1 <= padding <= 0:
        raise ValueError("normalized padding must be in [-1, 0]")
    width = sum(LEVELS[window])
    if not np.isfinite(scale) or not 0 <= scale <= 65504:
        raise ValueError("invalid TOS scale")
    parts = ["recent", "tos"] if recent_only else ["recent", "history", "tos"]
    meta = json.loads((source / "metadata.json").read_text())
    offsets = json.loads((source / "all/offsets.json").read_text())
    root.mkdir(parents=True, exist_ok=False)
    folder = root / "all"
    folder.mkdir()
    for filename in ("folds.json", "tokenizer.model", "texts.json", "all/offsets.json",
                     "all/targets.npy", "all/recent.npy", "all/history.npy"):
        if recent_only and filename == "all/history.npy":
            continue
        shutil.copyfile(source / filename, root / filename)
    targets = np.load(folder / "targets.npy")
    basis = symbol_basis(meta["vocab"])
    np.save(root / "symbol_basis.npy", basis)
    out = np.lib.format.open_memmap(folder / "tos.npy", "w+", meta["dtype"], (len(targets), width))
    for start, end in offsets.values():
        if targets[end-1] != meta["eos"]:
            raise ValueError("Missing EOS")
        out[start:end] = scale * encode(windows(targets[start:end-1], basis, window, padding))
    out.flush()
    meta.update(parts=parts, widths={k: width if k == "tos" else meta["vocab"] for k in parts},
                tos=dict(scale=scale, window=window, levels=LEVELS[window], seed=SEED, padding=padding, divisor=128, weights=[1,2]),
                source=str(source.resolve()))
    (root / "metadata.json").write_text(json.dumps(meta, indent=2))


def generator(shared):
    from features import examples

    meta = json.loads((shared / "metadata.json").read_text())
    basis = np.load(shared / "symbol_basis.npy")

    recent_only = "history" not in meta["widths"]
    padding = meta["tos"].get("padding", 0.0)
    window = meta["tos"]["window"]
    scale = meta["tos"].get("scale", 1.0)

    def batch(prefixes):
        result = []
        for prefix in prefixes:
            context = prefix[-meta["window"]:] if recent_only else prefix
            recent, history, _ = next(examples(context + [meta["eos"]], meta["vocab"],
                                               meta["bos"], start=len(context)))
            symbols = windows(np.asarray(prefix[-window:], dtype=int), basis, window, padding)[-1]
            bow = [recent] if recent_only else [recent, history]
            result.append(np.concatenate([*bow, scale * encode(symbols)]))
        return np.asarray(result, dtype=meta["dtype"])

    return batch
