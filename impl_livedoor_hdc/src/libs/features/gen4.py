"""直近と過去を別々に符号化し、学習バッチ単位で読み出す。"""

import json
from collections import deque
from contextlib import ExitStack

import numpy as np
from scipy import sparse

from ..tokenize_text import WINDOW
from .gen5 import WIDTHS, HashHistory, fit_idf
from .shards import ShardedMatrix, write_shards


VAR6_THRESHOLDS = (128, 256, 512, 1024, 2048, 4096)
RATIO6_SCALE = 0.25 / np.asarray(VAR6_THRESHOLDS, dtype=np.float32)


class Segment:
    def __init__(self, method, length, vectors, projection, weights):
        self.method = method
        self.tokens = deque(maxlen=length)
        self.vectors = vectors
        self.projection = projection
        self.weights = weights
        self.state = np.zeros(vectors.shape[1], dtype=np.int32)

    def add(self, token):
        if self.method == "hdc":
            self.state = np.roll(self.state, 1)
            if len(self.tokens) == self.tokens.maxlen:
                self.state -= np.roll(self.vectors[self.tokens[-1]], len(self.tokens))
            self.state += self.vectors[token]
        self.tokens.appendleft(token)

    def row(self):
        if self.method == "hdc":
            return np.sign(self.state).astype(np.int8)
        n = len(self.tokens)
        if callable(self.weights):
            x = np.arange(n)
            weights = self.weights(x)
        else:
            weights = self.weights
        counts = np.bincount(self.tokens, weights=weights, minlength=len(self.vectors))
        if self.method == "sum":
            return counts.astype(np.float32)
        ids = np.flatnonzero(counts)
        return np.einsum("i,ij->j", counts[ids], self.projection[ids]).astype(
            np.float32
        )


def processing_steps(config, side):
    """旧基底の過去処理は変換→正規化→倍率の順を維持する。"""
    if side == "past" and "past_transform_factor" not in config:
        old_mode = "max" if config.get("past_max_normalize") else "none"
        return (
            (config.get("past_transform", "none"), 1.0),
            (config.get("past_normalize", old_mode), config.get("past_factor", 1.0)),
        )
    return tuple(
        (config.get(f"{side}_{name}", "none"), config.get(f"{side}_{name}_factor", 1.0))
        for name in ("normalize", "transform")
    )


def process_row(row, steps):
    """各工程で処理を先に行い、none でも直後の倍率を適用する。"""
    for mode, factor in steps:
        if mode == "none" and factor == 1:
            continue
        row = row.astype(np.float32, copy=False)
        if mode == "log1p":
            np.log1p(row, out=row)
        elif mode in ("max", "l2"):
            divisor = np.abs(row).max() if mode == "max" else np.linalg.norm(row)
            if divisor:
                row /= divisor
        elif mode != "none":
            raise ValueError(f"未対応の特徴量処理: {mode}")
        if factor != 1:
            row *= factor
    return row


class SplitContext:
    def __init__(self, vectors, projection, config, idf=None):
        length = config["recent_length"]
        d = np.arange(1, length + 1)
        weights = {
            "inverse": 1 / d,
            "exp": np.exp(-(d - 1) / 8),
            "log": 1 / np.log2(d + 1),
        }[config["weight"]]
        self.recent = Segment(
            config["recent_feature"], length, vectors, projection, weights
        )
        for _ in range(length):
            self.recent.add(config["bos"])
        self.padding = length
        self.indicators = None
        self.ratio6 = config.get("length_ratio6", False)
        if self.ratio6 or config.get("length_var6"):
            self.special = (config["bos"], config["eos"])
            self.total = 0
            self.indicators = np.zeros(len(VAR6_THRESHOLDS), dtype=np.float32)
        self.counts = None
        if config.get("length_hash16"):
            self.counts = np.zeros(16, dtype=np.float32)
            self.special = (config["bos"], config["eos"])
        self.joint_l2 = config.get("joint_l2", False)
        self.recent_steps = processing_steps(config, "recent")
        self.past_steps = processing_steps(config, "past")
        if config["past_feature"] in WIDTHS:
            if idf is None or len(idf) != len(vectors) or config["past_length"] != "all":
                raise ValueError("Gen5 requires a matching IDF table and --past-length all")
            self.past = HashHistory(WIDTHS[config["past_feature"]], idf, config.get("columns"))
            return
        floor, scale = config["past_floor"], config["past_scale"]
        limit = config["past_length"]
        self.past = Segment(
            config["past_feature"],
            None if limit == "all" else int(limit),
            vectors,
            projection,
            lambda x: floor + (1 - floor) / (1 + x / scale) ** 2,
        )

    def add(self, token):
        if self.counts is not None and token not in self.special:
            self.counts[token % 16] += 1
        if self.indicators is not None and token not in self.special:
            self.total += 1
            if self.ratio6:
                np.minimum(self.total * RATIO6_SCALE, 0.25, out=self.indicators)
            elif self.total in VAR6_THRESHOLDS:
                self.indicators[VAR6_THRESHOLDS.index(self.total)] = 0.25
        if self.padding:
            self.padding -= 1
        else:
            self.past.add(self.recent.tokens[-1])
        self.recent.add(token)

    def parts(self):
        recent = process_row(self.recent.row(), self.recent_steps)
        past = process_row(self.past.row(), self.past_steps)
        if self.joint_l2:
            # 連結したベクトルのノルムを両区間に共通で適用する。
            recent = recent.astype(np.float32, copy=False)
            past = past.astype(np.float32, copy=False)
            norm = np.float32(
                np.sqrt(sum(np.sum(v.astype(np.float64) ** 2) for v in (recent, past)))
            )
            if norm:
                recent /= norm
                past /= norm
        if self.counts is not None:
            past = np.concatenate((past, np.log1p(self.counts)))
        if self.indicators is not None:
            past = np.concatenate((past, self.indicators))
        return recent, past

    def row(self):
        return np.concatenate(self.parts()).astype(np.float32)


def build(
    data,
    labels,
    output_x,
    output_y,
    output_basis,
    config,
    seed,
    hdc_dim,
    projection_dim,
    feature_shards,
):
    methods = (config["recent_feature"], config["past_feature"])
    if None in methods:
        raise ValueError("--recent-feature と --past-feature は両方指定してください")
    if "hdc" in methods and not hdc_dim:
        raise ValueError("hdc には正の --hdc-dim が必要です")
    if not 0 <= config["past_floor"] <= 1 or not 0 < config["past_scale"] < np.inf:
        raise ValueError("past-floor は0～1、past-scale は正の有限値です")
    vocab = data["vocab"]

    idf = fit_idf(data, WINDOW) if methods[1] in WIDTHS else None

    def signs(dim):
        rng = np.random.default_rng(seed)
        return rng.integers(0, 2, (vocab, dim), dtype=np.int8) * 2 - 1

    vectors = signs(hdc_dim if "hdc" in methods else 0)
    projection = signs(projection_dim if "rp" in methods else 0).astype(np.float32)
    projection /= np.sqrt(projection_dim)
    np.savez(
        output_basis,
        vectors=vectors,
        projection=projection,
        bos=data["bos"],
        eos=data["eos"],
        weight=config["weight"],
        split=json.dumps(config),
        **({"idf": idf} if idf is not None else {}),
    )
    np.save(output_y, np.asarray(labels, dtype=np.int32))

    # W は CSR、H/R は固定長の行。256行ずつ書き、全記事分の行列を保持しない。
    dimensions = {"sum": vocab, "hdc": hdc_dim, "rp": projection_dim, **WIDTHS}
    widths = [dimensions[m] for m in methods]
    if any(config.get(key) for key in ("length_hash16", "length_var6", "length_ratio6")):
        if methods[1] not in WIDTHS:
            raise ValueError("Length features require TF-IDF history")
        widths[1] += 16 if config.get("length_hash16") else len(VAR6_THRESHOLDS)
    # The matrix reader uses "sum" for CSR storage. Keep the actual feature
    # name in the basis and metadata for generation.
    storage = tuple("sum" if m in WIDTHS else m for m in methods)
    norms = np.zeros(2)
    dtypes = []
    for i, method in enumerate(methods):
        steps = processing_steps(config, ("recent", "past")[i])
        scaled = config["joint_l2"] or any(
            mode == "l2" or factor != 1 for mode, factor in steps
        )
        dtypes.append("i1" if method == "hdc" and not scaled else "f4")

    def blocks():
        buffers = [np.empty((256, w), dtype=dt) for w, dt in zip(widths, dtypes)]
        start = 0
        for ids in data["documents"].values():
            ctx = SplitContext(vectors, projection, config, idf)
            for token in ids[WINDOW:]:
                buffers[0][start % 256], buffers[1][start % 256] = ctx.parts()
                ctx.add(token)
                start += 1
                if start % 256 and start != len(labels):
                    continue
                size = (start - 1) % 256 + 1
                pieces = []
                for i, buffer in enumerate(buffers):
                    rows = buffer[:size]
                    norms[i] += np.linalg.norm(rows.astype(np.float32), axis=1).sum()
                    pieces.append(
                        sparse.csr_matrix(rows) if storage[i] == "sum" else rows.copy()
                    )
                yield pieces

    if feature_shards > 1:
        storage_bytes = write_shards(
            output_x, storage, widths, len(labels), feature_shards, seed, blocks()
        )
    else:
        pointers = np.zeros((2, len(labels) + 1), dtype=np.int64)
        with ExitStack() as stack:

            def stream(i, suffix):
                return stack.enter_context(
                    output_x.with_suffix(f".{i}.{suffix}").open("wb")
                )

            values = [stream(i, "values") for i in range(2)]
            indices = [
                stream(i, "indices") if m == "sum" else None
                for i, m in enumerate(storage)
            ]
            start = 0
            for pieces in blocks():
                stop = start + pieces[0].shape[0]
                for i, block in enumerate(pieces):
                    if indices[i] is None:
                        block.tofile(values[i])
                    else:
                        block.data.tofile(values[i])
                        block.indices.tofile(indices[i])
                        p = pointers[i]
                        p[start + 1 : stop + 1] = p[start] + block.indptr[1:].astype(
                            np.int64
                        )
                start = stop
            storage_bytes = sum(f.tell() for f in values + indices if f is not None)
        np.savez(
            output_x, segments=storage, widths=widths, pointers=pointers, dtypes=dtypes
        )
    return dict(
        **config,
        seed=seed,
        samples=len(labels),
        feature_shards=min(feature_shards, len(labels)),
        feature_bytes=storage_bytes + output_x.stat().st_size,
        dimensions=sum(widths),
        hdc_dim=vectors.shape[1],
        projection_dim=projection.shape[1],
        mean_l2=dict(zip(("recent", "past"), (norms / len(labels)).tolist())),
    )


class SplitMatrix:
    def __init__(self, path, archive):
        pointers = archive["pointers"]
        widths = archive["widths"]
        n = pointers.shape[1] - 1
        self.shape = (n, int(sum(widths)))
        self.parts = []
        for i, (method, width) in enumerate(zip(archive["segments"], widths)):
            values = path.with_suffix(f".{i}.values")
            if method == "sum":
                p = pointers[i]
                if not p[-1]:
                    part = sparse.csr_matrix((n, width), dtype=np.float32)
                else:
                    indices = path.with_suffix(f".{i}.indices")
                    part = sparse.csr_matrix(
                        (
                            np.memmap(values, "f4", "r"),
                            np.memmap(indices, "i4", "r"),
                            p,
                        ),
                        shape=(n, width),
                    )
            else:
                dtype = "i1" if method == "hdc" else "f4"
                if "dtypes" in archive:
                    dtype = str(archive["dtypes"][i])
                part = np.memmap(values, dtype, "r", shape=(n, width))
            self.parts.append(part)

    def __getitem__(self, ids):
        return sparse.hstack(
            [sparse.csr_matrix(part[ids], dtype=np.float32) for part in self.parts],
            format="csr",
        )


def load_matrix(path):
    with np.load(path) as archive:
        if "shard_offsets" in archive:
            return ShardedMatrix(path, archive)
        if "segments" in archive:
            return SplitMatrix(path, archive)
    return sparse.load_npz(path)
