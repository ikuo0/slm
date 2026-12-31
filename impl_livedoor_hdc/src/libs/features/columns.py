"""Read aligned rows from independent feature files in command-line order."""
from pathlib import Path

import numpy as np
from scipy import sparse

from .gen4 import SplitMatrix, load_matrix
from .shards import ShardedMatrix


class FeatureColumns:
    def __init__(self, parts):
        self.parts = parts
        self.shape = (parts[0].shape[0], sum(part.shape[1] for part in parts))

    def __getitem__(self, ids):
        rows = [sparse.csr_matrix(part[ids], dtype=np.float32) for part in self.parts]
        return sparse.hstack(rows, format="csr", dtype=np.float32)


def load_features(paths):
    if not paths:
        raise ValueError("特徴量ファイルを1つ以上指定してください")
    parts = []
    for path in map(Path, paths):
        if path.suffix == ".npy":
            part = np.load(path, mmap_mode="r")
            if part.ndim != 2 or part.dtype.kind not in "fiub":
                raise ValueError(f"特徴量には数値の2次元配列が必要です: {path}")
        else:
            part = load_matrix(path)
        if parts and part.shape[0] != parts[0].shape[0]:
            raise ValueError(f"特徴量の行数が一致しません: {path}")
        # Flatten split archives so each batch needs only one horizontal join.
        if isinstance(part, SplitMatrix):
            parts.extend(part.parts)
        else:
            parts.append(part)
    if len(parts) == 1 and isinstance(parts[0], ShardedMatrix):
        return parts[0]
    return FeatureColumns(parts)
