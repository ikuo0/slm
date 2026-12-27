"""固定した隠れ層の出力から、次トークン分類層の初期値を求める。"""

import time

import numpy as np
from scipy.linalg import solve


def initialize(model, x, y, batch_size: int, *, ridge: float = 1e-3) -> dict:
    """Keras Sequential の最終 Dense だけを書き換え、記録用の統計を返す。

    x は行スライスで疎行列を返す特徴量、y は同じ順序のトークン ID。
    最後の定数列がバイアスを表し、この列は正則化しない。
    """
    from tensorflow import keras

    start = time.monotonic()
    output = model.layers[-1]
    if batch_size < 1 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ELM のバッチサイズと正則化係数は正の値が必要です")
    if y.shape != (x.shape[0],) or not y.size or y.dtype.kind not in "iu":
        raise ValueError("ELM には特徴量と同じ行数の整数ラベルが必要です")
    if y.min() < 0 or y.max() >= output.units:
        raise ValueError("ELM のラベルが語彙範囲外です")

    hidden = keras.Model(model.inputs[0], output.input)
    width = int(output.kernel.shape[0]) + 1
    gram = np.zeros((width, width), dtype=np.float64)
    # 語彙ごとに連続した領域に加算し、巨大な one-hot 教師行列を避ける。
    sums = np.zeros((output.units, width), dtype=np.float64)
    from ..features.shards import ShardedMatrix

    def batches():
        if isinstance(x, ShardedMatrix):
            yield from x.batches(y, 0, batch_size)
        else:
            for offset in range(0, len(y), batch_size):
                rows = slice(offset, offset + batch_size)
                yield x[rows], y[rows]

    for features, labels in batches():
        values = hidden(features.toarray(), training=False).numpy()
        design = np.ones((len(values), width), dtype=np.float64)
        design[:, :-1] = values
        gram += design.T @ design
        np.add.at(sums, labels, design)

    indices = np.arange(width - 1)
    gram[indices, indices] += ridge
    weights = solve(gram, sums.T, assume_a="pos")
    if not np.isfinite(weights).all():
        raise ValueError("ELM の出力層に非有限値があります")
    output.set_weights([weights[:-1], weights[-1]])
    seconds = time.monotonic() - start
    print(f"ELM {len(y)} 件、正則化係数={ridge}、{seconds:.2f} 秒", flush=True)
    return dict(samples=len(y), ridge=ridge, seconds=seconds)
