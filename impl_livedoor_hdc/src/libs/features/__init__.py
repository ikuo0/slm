"""短期の重み付き頻度と長期の巡回シフト和を逐次計算する。"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path

import numpy as np
from scipy import sparse

from ..tokenize_text import WINDOW

STAGE_MODES = ("none", "max", "l2", "log1p")
DEFAULT_HDC_DIM = 0
DEFAULT_HDC_CONTEXT_LENGTH = 1000


def physical_cores() -> int:
    """Linux では実行可能な論理 CPU を SMT の兄弟ごとにまとめる。"""
    if not hasattr(os, "sched_getaffinity"):
        return os.cpu_count() or 1
    cpus = os.sched_getaffinity(0)
    root = Path("/sys/devices/system/cpu")
    try:
        siblings = {
            (root / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for cpu in cpus
        }
        if siblings and "" not in siblings:
            return len(siblings)
    except OSError:
        pass
    return len(cpus) or 1


def _dimension(value: str | int) -> int:
    if int(value) < 0:
        raise ValueError("HDC 次元数は0以上の整数を指定してください")
    return int(value)


def _positive(value: str | int) -> int:
    if int(value) < 1:
        raise ValueError("1以上の整数を指定してください")
    return int(value)


def add_feature_options(parser: argparse.ArgumentParser) -> None:
    """特徴量作成に共通のオプションを登録する。"""
    parser.add_argument(
        "--threds",
        "--threads",
        dest="threads",
        type=_positive,
        default=8,
        help="文書単位の並列数（既定8、物理コア数まで）",
    )
    parser.add_argument(
        "--weight", choices=["inverse", "exp", "log"], default="inverse"
    )
    parser.add_argument("--seed", type=int, default=42, help="HDC 基底の乱数シード")
    parser.add_argument(
        "--hdc-dim",
        type=_dimension,
        default=DEFAULT_HDC_DIM,
        help="HDC の次元数（0で無効、既定 %(default)s）",
    )
    parser.add_argument(
        "--hdc-context-length",
        type=_positive,
        default=DEFAULT_HDC_CONTEXT_LENGTH,
        help="HDC に保持するトークン数（既定 %(default)s）",
    )

    from .gen5 import WIDTHS

    parser.add_argument("--recent-feature", choices=("sum", "hdc", "rp"))
    parser.add_argument("--past-feature", choices=("sum", "hdc", "rp", *WIDTHS))
    parser.add_argument("--recent-length", type=_positive, default=WINDOW)
    parser.add_argument(
        "--past-length", default="all", type=lambda v: v if v == "all" else _positive(v)
    )
    parser.add_argument(
        "--past-weight", choices=("inverse-square",), default="inverse-square"
    )
    parser.add_argument("--past-scale", type=float, default=32.0)
    parser.add_argument(
        "--joint-l2", action="store_true", help="直近と過去を連結してから全体をL2正規化"
    )
    for section in ("recent", "past"):
        for stage, label in (("normalize", "先工程"), ("transform", "後工程")):
            option = f"--{section}-{stage}"
            parser.add_argument(
                option,
                choices=STAGE_MODES,
                default="none",
                help=f"{label}の処理（log1p は sum 専用）",
            )
            parser.add_argument(
                option + "-factor",
                type=float,
                default=1.0,
                help=f"{label}の直後に掛ける倍率（既定1.0）",
            )
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--length-var6", action="store_true", help="本文長128～4096の累積6列を追加")
    length.add_argument("--length-ratio6", action="store_true", help="本文長の比率6列（上限0.25）")
    length.add_argument("--length-hash16", action="store_true", help="本文全体の16次元累積ハッシュにlog1pを適用")
    parser.add_argument("--past-floor", type=float, default=0.02)
    parser.add_argument(
        "--feature-shards",
        type=_positive,
        default=100,
        help="Gen4の分割数（既定100、1で従来形式）",
    )
    parser.add_argument("--projection-dim", type=_positive, default=2000)


class Context:
    def __init__(
        self,
        vectors: np.ndarray,
        prefix: list[int],
        weight: str,
        hdc_context_length: int = DEFAULT_HDC_CONTEXT_LENGTH,
    ):
        self.vectors = vectors
        self.history = deque(maxlen=_positive(hdc_context_length))
        self.short = deque(reversed(prefix), maxlen=WINDOW)
        self.state = np.zeros(vectors.shape[1], dtype=np.int32)
        d = np.arange(1, WINDOW + 1)
        self.weights = {
            "inverse": 1 / d,
            "exp": np.exp(-(d - 1) / 8),
            "log": 1 / np.log2(d + 1),
        }[weight]

    def add(self, token: int) -> None:
        self.short.appendleft(token)
        if not self.state.size:
            return
        self.state = np.roll(self.state, 1)
        if len(self.history) == self.history.maxlen:
            # 最古のベクトルは保持長の分だけシフトされた位置で除去する。
            self.state -= np.roll(self.vectors[self.history[0]], len(self.history))
        self.state += self.vectors[token]
        self.history.append(token)

    def row(self) -> np.ndarray:
        local = np.bincount(
            self.short, weights=self.weights, minlength=len(self.vectors)
        )
        if not self.state.size:
            return local.astype(np.float32)
        return np.concatenate((local, np.sign(self.state))).astype(np.float32)


def _document_features(ids, vectors, weight, hdc_context_length):
    """文書ごとに履歴を初期化し、同じ行・同じ語彙の重みを近い順に加算する。"""
    ctx = Context(vectors, ids[:WINDOW], weight, hdc_context_length)
    vocab, dim = vectors.shape
    tokens = np.asarray(ids, dtype=np.int64)
    targets = tokens[WINDOW:]
    windows = np.lib.stride_tricks.sliding_window_view(tokens[:-1], WINDOW)
    # 語彙全体の密行列をスレッドごとに確保せず、出現した列だけを集計する。
    keys = windows[:, ::-1] + np.arange(len(targets))[:, None] * vocab
    unique, index = np.unique(keys.ravel(), return_inverse=True)
    values = np.bincount(index, weights=np.tile(ctx.weights, len(targets)))
    local = sparse.csr_matrix(
        (values.astype(np.float32), divmod(unique, vocab)),
        shape=(len(targets), vocab),
    )
    if not dim:
        return local

    blocks = []
    for start in range(0, len(targets), 256):
        batch = targets[start : start + 256]
        rows = np.empty((len(batch), dim), dtype=np.float32)
        for row, token in zip(rows, batch):
            np.sign(ctx.state, out=row)
            ctx.add(token)
        blocks.append(sparse.csr_matrix(rows))
    return sparse.hstack((local, sparse.vstack(blocks)), format="csr")


def run(
    input_tokens: Path,
    output_x: Path,
    output_y: Path,
    output_basis: Path,
    weight: str = "inverse",
    seed: int = 42,
    hdc_dim: int = DEFAULT_HDC_DIM,
    hdc_context_length: int = DEFAULT_HDC_CONTEXT_LENGTH,
    threads: int = 8,
    recent_feature=None,
    past_feature=None,
    recent_length=WINDOW,
    past_length="all",
    past_weight="inverse-square",
    past_scale=32.0,
    past_floor=0.02,
    projection_dim=2000,
    recent_normalize="none",
    recent_normalize_factor=1.0,
    recent_transform="none",
    recent_transform_factor=1.0,
    past_normalize="none",
    past_normalize_factor=1.0,
    past_transform="none",
    past_transform_factor=1.0,
    joint_l2=False,
    feature_shards=100,
    length_hash16=False,
    length_var6=False,
    length_ratio6=False,
) -> dict:
    if sum((length_var6, length_ratio6, length_hash16)) > 1:
        raise ValueError("Select only one length feature")
    if (length_var6 or length_ratio6) and (not recent_feature or not past_feature):
        raise ValueError("Length indicators require split features")
    threads = min(_positive(threads), physical_cores())
    hdc_dim = _dimension(hdc_dim)
    hdc_context_length = _positive(hdc_context_length)
    stages = dict(
        recent_normalize=recent_normalize,
        recent_normalize_factor=recent_normalize_factor,
        recent_transform=recent_transform,
        recent_transform_factor=recent_transform_factor,
        past_normalize=past_normalize,
        past_normalize_factor=past_normalize_factor,
        past_transform=past_transform,
        past_transform_factor=past_transform_factor,
    )
    for side, feature in (("recent", recent_feature), ("past", past_feature)):
        if joint_l2 and not feature:
            raise ValueError("--joint-l2 には直近と過去の両方式が必要です")
        for stage in ("normalize", "transform"):
            key = f"{side}_{stage}"
            flag = f"--{side}-{stage}"
            mode, factor = stages[key], stages[key + "_factor"]
            if mode not in STAGE_MODES:
                raise ValueError(f"{flag} の処理が不正です: {mode}")
            if not 0 <= factor <= np.finfo(np.float32).max:
                raise ValueError(f"{flag}-factor は0以上の有限値を指定してください")
            if mode == "log1p" and feature != "sum":
                raise ValueError(f"{flag} log1p は --{side}-feature sum 専用です")
            if mode != "none" or factor != 1:
                if not feature:
                    raise ValueError(f"{flag} の調整には --{side}-feature が必要です")
                if joint_l2:
                    raise ValueError("--joint-l2 と区間別の処理・倍率は併用できません")
    data = json.loads(input_tokens.read_text(encoding="utf8"))
    if "bos" not in data:
        raise ValueError("開始記号のない旧形式です。トークン化から再実行してください")
    documents = data["documents"].values()
    labels = []
    for ids in documents:
        if ids[:WINDOW] != [data["bos"]] * WINDOW or ids[-1] != data["eos"]:
            raise ValueError("文書には先頭の BOS 32個と末尾の EOS が必要です")
        labels.extend(ids[WINDOW:])

    if recent_feature is not None or past_feature is not None:
        from .gen4 import build

        config = dict(
            recent_feature=recent_feature,
            past_feature=past_feature,
            recent_length=recent_length,
            past_length=past_length,
            past_weight=past_weight,
            past_scale=past_scale,
            past_floor=past_floor,
            joint_l2=joint_l2,
            **stages,
            weight=weight,
            bos=data["bos"],
            length_hash16=length_hash16,
            length_var6=length_var6,
            length_ratio6=length_ratio6,
            eos=data["eos"],
        )
        return build(
            data,
            labels,
            output_x,
            output_y,
            output_basis,
            config,
            seed,
            hdc_dim,
            projection_dim,
            _positive(feature_shards),
        )

    # 0次元でも語彙数を行数に残し、推定側の基底ファイル形式を統一する。
    shape = (data["vocab"], hdc_dim)
    if hdc_dim:
        vectors = (
            np.random.default_rng(seed).integers(0, 2, shape, dtype=np.int8) * 2 - 1
        )
    else:
        vectors = np.empty(shape, dtype=np.int8)
    np.savez(
        output_basis,
        vectors=vectors,
        bos=data["bos"],
        eos=data["eos"],
        weight=weight,
        hdc_dim=hdc_dim,
        hdc_context_length=hdc_context_length,
    )
    vectors.flags.writeable = False

    def build(ids):
        return _document_features(ids, vectors, weight, hdc_context_length)

    # map は完了順によらず文書の入力順で結果を返す。
    with ThreadPoolExecutor(max_workers=threads) as pool:
        blocks = list(pool.map(build, documents))
    sparse.save_npz(output_x, sparse.vstack(blocks, format="csr"))
    np.save(output_y, np.asarray(labels, dtype=np.int32))
    return dict(
        threads=threads,
        samples=len(labels),
        dimensions=len(vectors) + hdc_dim,
        hdc_dim=hdc_dim,
        hdc_context_length=hdc_context_length,
        weight=weight,
        seed=seed,
    )
