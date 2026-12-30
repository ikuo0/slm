"""Controlled damage to five-token windows with a fixed center or right anchor."""

import csv
from itertools import combinations
import numpy as np
from corpus import OUT, VOCAB, sp
from features import context

DEST = OUT / "pce_perturb"
SEED, GROUPS, SIZE = 42, 64, 32
ANCHORS = {"center": 2, "right": 4}


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(length > 0, length, 1)


def windows(ids, offsets, special):
    # Exclude any crossing of document boundaries, even for short documents.
    starts = np.ones(len(ids), dtype=bool)
    for end in offsets[1:]:
        starts[max(0, end - 4) : end] = False
    view = np.lib.stride_tricks.sliding_window_view(ids, 5)
    valid = ~np.isin(ids, special)
    for i in range(5):
        starts[: len(view)] &= valid[i : i + len(view)]
    return np.flatnonzero(starts)


def sample(ids, starts, anchor, rng):
    # Reserve one group per target ID with 32 distinct original windows.
    # Only the first 100,000 random windows are used to build the sampling pool.
    groups = {}
    for i in rng.choice(starts, min(len(starts), 100000), replace=False):
        x = ids[i : i + 5]
        group = groups.setdefault(int(x[anchor]), {})
        if len(group) < SIZE:
            group.setdefault(x.tobytes(), i)
    eligible = sorted(k for k, g in groups.items() if len(g) == SIZE)
    chosen = rng.choice(eligible, GROUPS, replace=False)
    pos = np.concatenate([list(groups[k].values()) for k in chosen])
    return pos, ids[pos[:, None] + np.arange(5)]


def column_table(ids, offsets, base, anchor):
    # Average each relative-position column over occurrences of a vocabulary ID.
    result = np.zeros((len(base), 5, 3))
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        doc = ids[lo:hi]
        padded = np.pad(base[doc], ((anchor, 4 - anchor), (0, 0)))
        for j in range(5):
            np.add.at(result[:, j], doc, padded[j : j + len(doc)])
    result /= np.bincount(ids, minlength=len(base)).clip(1)[:, None, None]
    result[:, anchor] = base
    return result


def representations(tokens, anchor, columns, fixed):
    # -1 represents a missing observation. The appended row is always zero.
    base = columns[:, anchor]
    x = np.vstack((base, np.zeros(3)))[tokens]
    t = x[:, anchor]
    others = [j for j in range(5) if j != anchor]
    local = dict(context(list(x.transpose(1, 0, 2)), anchor))
    yield "TBE3", t
    yield "Mean5", x.mean(axis=1)
    yield "Mean4+T", np.column_stack((t, x[:, others].sum(1) / 4))
    for key in ("PWS", "SD", "AOP"):
        yield key + "+T", np.column_stack((t, local[key]))
    yield "SD6", local["SD"]
    for label, table in (
        ("PCE9", fixed),
        ("ColumnMean15", columns.reshape(len(base), 15)),
    ):
        table = np.vstack((table, np.zeros(table.shape[1])))
        y = table[tokens]
        yield label + "-fixed", y[:, anchor]
        yield label + "-seq", y.reshape(len(y), -1)
        if label == "PCE9":
            yield "PCE9-unit-seq", unit(y).reshape(len(y), -1)
    yield "TBE3-seq", x.reshape(len(x), -1)


def damage(original, anchor, rng, available):
    yield "self", (), original
    other = [j for j in range(5) if j != anchor]
    for count in (1, 2):
        for positions in combinations(range(5), count):
            mask = original.copy()
            mask[:, positions] = -1
            yield "mask", positions, mask
            replace = original.copy()
            for j in positions:
                src = np.searchsorted(available, original[:, j])
                idx = rng.integers(len(available) - 1, size=len(src))
                replace[:, j] = available[idx + (idx >= src)]
            yield "replace", positions, replace
            if anchor not in positions:
                yield "delete", positions, compact(mask, anchor)
    for a, b in combinations(other, 2):
        swap = original.copy()
        swap[:, [a, b]] = original[:, [b, a]]
        yield "swap", (a, b), swap
    rev = original.copy()
    rev[:, other] = original[:, other[::-1]]
    yield "reverse", tuple(other), rev
    yield "same_target", tuple(other), np.roll(
        original.reshape(-1, SIZE, 5), 1, axis=1
    ).reshape(-1, 5)
    yield "other_target", tuple(range(5)), np.roll(original, SIZE, axis=0)


def compact(mask, anchor):
    x = mask.copy()
    # Move survivors toward the anchor without crossing it.
    for side in (list(range(anchor - 1, -1, -1)), list(range(anchor + 1, 5))):
        if side:
            a = mask[:, side]
            x[:, side] = np.take_along_axis(
                a, np.argsort(a < 0, axis=1, kind="stable"), axis=1
            )
    return x


def measure(q, ref):
    # Ties share credit uniformly across candidates at the maximum.
    q = unit(q).reshape(-1, SIZE, q.shape[-1])
    ref = unit(ref).reshape(-1, SIZE, ref.shape[-1])
    scores = (q @ ref.transpose(0, 2, 1)).round(10)
    return measures(scores, (q * q).sum(-1) > 0, (ref * ref).sum(-1) > 0)


def measures(scores, qvalid, rvalid):
    truth = np.diagonal(scores, axis1=1, axis2=2)
    valid = qvalid & rvalid
    scores = np.where(rvalid[:, None, :], scores, -np.inf)
    best = scores.max(-1)
    hits = (truth == best) & valid
    tied = (scores == best[:, :, None]).sum(-1)
    credit = hits / np.maximum(tied, 1)
    sim = np.where(valid, truth, np.nan)
    return sim.ravel(), credit.ravel(), (hits & (tied == 1)).ravel()


def evaluate(name, anchor_name, ids, offsets, starts, available, base, fixed, folder):
    anchor = ANCHORS[anchor_name]
    rng = np.random.default_rng(SEED)
    pos, orig = sample(ids, starts, anchor, rng)
    columns = column_table(ids, offsets, base, anchor)
    np.save(folder / f"{anchor_name}_columns.npy", columns)
    np.savez(folder / f"{anchor_name}_queries.npz", positions=pos, ids=orig)
    refs = dict(representations(orig, anchor, columns, fixed))
    rows = []
    saved = {}
    for no, (op, positions, x) in enumerate(damage(orig, anchor, rng, available)):
        saved[f"x{no:02}"] = x
        eq = x[:, None, :] == orig.reshape(-1, SIZE, 5).repeat(SIZE, axis=0)
        n = (x >= 0).sum(1)
        matches = eq.sum(-1).reshape(-1, SIZE, SIZE)
        onehot = matches / np.sqrt(5 * n.reshape(-1, SIZE, 1))
        valid = np.ones((GROUPS, SIZE), bool)
        methods = {
            "ID-match": measures(matches / 5, valid, valid),
            "OneHot": measures(onehot, valid, valid),
        }
        for label, features in representations(x, anchor, columns, fixed):
            methods[label] = measure(features, refs[label])
        for label, (sim, top, unique) in methods.items():
            ok = np.isfinite(sim)
            rows.append(
                dict(
                    corpus=name,
                    anchor=anchor_name,
                    case=no,
                    operation=op,
                    relative=" ".join(f"{j-anchor:+d}" for j in positions),
                    count=len(positions),
                    target_changed=int(anchor in positions),
                    method=label,
                    n=len(x),
                    valid=int(ok.sum()),
                    similarity=float(sim[ok].mean()) if ok.any() else "",
                    top1="" if op.endswith("_target") else float(top.mean()),
                    unique_top1="" if op.endswith("_target") else float(unique.mean()),
                    changed=float((x != orig).any(1).mean()),
                )
            )
    np.savez_compressed(folder / f"{anchor_name}_variants.npz", **saved)
    write(folder / f"{anchor_name}.csv", rows)
    return rows


def example(name, t, alignment, columns, fixed):
    anchor = ANCHORS[alignment]
    texts = [
        "自転車に乗って駅まで行った",
        "自転車に乗って駅に行った",
        "自転車に乗って駅まで向かった",
        "自転車に乗って駅まで泳いだ",
        "自転車で駅まで行った",
        "自転車に乗って駅まで急いで行った",
        "自転車に乗って駅まで行かなかった",
    ]

    def align(s):
        ids = t.encode(s)
        i = (
            next(j for j, v in enumerate(t.encode(s, out_type=str)) if "駅" in v)
            if anchor == 2
            else len(ids) - 1
        )
        return [
            ids[j] if 0 <= j < len(ids) else -1
            for j in range(i - anchor, i - anchor + 5)
        ]

    x = np.array([align(s) for s in texts])
    for label, y in representations(x, anchor, columns, fixed):
        z = unit(y)
        for s, v, score, row in zip(texts, x, z @ z[0], z):
            yield dict(
                corpus=name,
                anchor=alignment,
                text=s,
                window=" ".join(t.id_to_piece(int(i)) if i >= 0 else "□" for i in v),
                method=label,
                similarity=float(score) if row.any() and z[0].any() else "",
            )


def run():
    all_rows = []
    examples = []
    for name in VOCAB:
        src = OUT / "alpha_sd" / name
        folder = DEST / name
        folder.mkdir(parents=True, exist_ok=True)
        ids = np.load(src / "ids.npy")
        offsets = np.load(src / "offsets.npy")
        fixed = np.load(src / "A05.table.npy").astype(float)
        tokenizer = sp.SentencePieceProcessor(model_file=str(src / "tokenizer.model"))
        special = [
            tokenizer.unk_id(),
            tokenizer.bos_id(),
            tokenizer.eos_id(),
            tokenizer.pad_id(),
        ]
        starts = windows(ids, offsets, special)
        available = np.setdiff1d(np.unique(ids), special)
        for anchor in ANCHORS:
            print(name, anchor, len(starts), flush=True)
            all_rows += evaluate(
                name,
                anchor,
                ids,
                offsets,
                starts,
                available,
                fixed[:, :3],
                fixed,
                folder,
            )
            examples.extend(
                example(
                    name,
                    tokenizer,
                    anchor,
                    np.load(folder / f"{anchor}_columns.npy"),
                    fixed,
                )
            )
    write(DEST / "examples.csv", examples)
    write(DEST / "results.csv", all_rows)


if __name__ == "__main__":
    run()
