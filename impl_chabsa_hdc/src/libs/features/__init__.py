"""短期の重み付き頻度と長期の巡回シフト和を逐次計算する。"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from scipy import sparse

from ..tokenize_text import WINDOW

DEFAULT_HDC_DIM = 1000
DEFAULT_HDC_CONTEXT_LENGTH = 1000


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


def run(
    input_tokens: Path,
    output_x: Path,
    output_y: Path,
    output_basis: Path,
    weight: str = "inverse",
    seed: int = 42,
    hdc_dim: int = DEFAULT_HDC_DIM,
    hdc_context_length: int = DEFAULT_HDC_CONTEXT_LENGTH,
) -> dict:
    hdc_dim = _dimension(hdc_dim)
    hdc_context_length = _positive(hdc_context_length)
    data = json.loads(input_tokens.read_text(encoding="utf8"))
    # 0次元でも語彙数を行数に残し、推定側の基底ファイル形式を統一する。
    shape = (data["vocab"], hdc_dim)
    if hdc_dim:
        vectors = (
            np.random.default_rng(seed).integers(0, 2, shape, dtype=np.int8) * 2 - 1
        )
    else:
        vectors = np.empty(shape, dtype=np.int8)
    if "bos" not in data:
        raise ValueError("開始記号のない旧形式です。トークン化から再実行してください")
    np.savez(
        output_basis,
        vectors=vectors,
        bos=data["bos"],
        eos=data["eos"],
        weight=weight,
        hdc_dim=hdc_dim,
        hdc_context_length=hdc_context_length,
    )
    labels, blocks, batch = [], [], []
    for ids in data["documents"].values():
        if ids[:WINDOW] != [data["bos"]] * WINDOW or ids[-1] != data["eos"]:
            raise ValueError("文書には先頭の BOS 32個と末尾の EOS が必要です")
        # BOS は短期文脈だけに使い、HDC と正解には含めない。
        ctx = Context(vectors, ids[:WINDOW], weight, hdc_context_length)
        for token in ids[WINDOW:]:
            batch.append(ctx.row())
            labels.append(token)
            ctx.add(token)
            if len(batch) == 256:
                blocks.append(sparse.csr_matrix(np.asarray(batch)))
                batch.clear()
    if batch:
        blocks.append(sparse.csr_matrix(np.asarray(batch)))
    sparse.save_npz(output_x, sparse.vstack(blocks, format="csr"))
    np.save(output_y, np.asarray(labels, dtype=np.int32))
    return dict(
        samples=len(labels),
        dimensions=len(vectors) + hdc_dim,
        hdc_dim=hdc_dim,
        hdc_context_length=hdc_context_length,
        weight=weight,
        seed=seed,
    )
