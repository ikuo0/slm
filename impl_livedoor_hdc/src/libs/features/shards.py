"""Gen4 の行を作成時に均等分配し、学習時はファイル単位で先読みする。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy import sparse


def _path(index, number):
    return index.with_suffix(f".part-{number:03d}.bin")


def _stack(parts):
    if sparse.issparse(parts[0]):
        return sparse.vstack(parts, format="csr")
    return np.concatenate(parts)


def write_shards(index, methods, widths, n, count, seed, blocks):
    """各ファイルは NPY 配列の列。W は CSR の3配列、H/R は密配列で保存。"""
    count = min(count, n)
    rng = np.random.default_rng(seed)
    assignment = rng.permutation(n) % count
    # ファイル内は元の行順。y は変更せず、元の行番号で対応付ける。
    ids = np.argsort(assignment, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(assignment))]
    with ExitStack() as stack:
        streams = [
            stack.enter_context(_path(index, i).open("wb", buffering=1024 * 1024))
            for i in range(count)
        ]
        start = 0
        pending = []
        for block in blocks:
            pending.append(block)
            stop = start + sum(pair[0].shape[0] for pair in pending)
            if stop - start < 4096 and stop < n:
                continue
            parts = [_stack(group) for group in zip(*pending)]
            pending.clear()
            groups = assignment[start:stop]
            for i, stream in enumerate(streams):
                rows = np.flatnonzero(groups == i)
                if not rows.size:
                    continue
                buf = BytesIO()
                for part in parts:
                    selected = part[rows]
                    if sparse.issparse(selected):
                        for array in (selected.indptr, selected.indices, selected.data):
                            np.save(buf, array, allow_pickle=False)
                    else:
                        np.save(buf, selected, allow_pickle=False)
                stream.write(buf.getbuffer())
            start = stop
        if start != n:
            raise ValueError("分割した特徴量とラベルの件数が一致しません")
        size = sum(stream.tell() for stream in streams)
    np.savez(index, segments=methods, widths=widths, shard_offsets=offsets, row_ids=ids)
    return size


class ShardedMatrix:
    def __init__(self, path, archive):
        self.path = Path(path)
        self.methods = archive["segments"]
        self.widths = archive["widths"]
        self.offsets = archive["shard_offsets"]
        self.ids = archive["row_ids"]
        self.shape = (len(self.ids), int(sum(self.widths)))
        self.count = len(self.offsets) - 1

    def _load(self, number):
        """分割全体を順次読み込み、メモリ上で各区間を連結する。"""
        lo, hi = self.offsets[number : number + 2]
        chunks = [[], []]
        remaining = hi - lo
        # np.fromfile の配列ごとのシークを避け、ディスクからは一括で読む。
        with BytesIO(_path(self.path, number).read_bytes()) as stream:
            while remaining:
                for i, (method, width) in enumerate(zip(self.methods, self.widths)):
                    first = np.load(stream, allow_pickle=False)
                    if method == "sum":
                        cols = np.load(stream, allow_pickle=False)
                        data = np.load(stream, allow_pickle=False)
                        piece = sparse.csr_matrix(
                            (data, cols, first), shape=(len(first) - 1, width)
                        )
                    else:
                        piece = first
                    chunks[i].append(piece)
                length = chunks[0][-1].shape[0]
                if not 0 < length <= remaining or length != chunks[1][-1].shape[0]:
                    raise ValueError("分割ファイルの行数が不正です")
                remaining -= length
        return [_stack(group) for group in chunks]

    @staticmethod
    def _rows(parts, local):
        return sparse.hstack(
            [sparse.csr_matrix(p[local], dtype=np.float32) for p in parts], format="csr"
        )

    def __getitem__(self, ids):
        """初期化用の任意行取得。通常の学習は batches で順次読み込む。"""
        positions = np.empty_like(self.ids)
        positions[self.ids] = np.arange(len(self.ids))
        selected = np.atleast_1d(positions[ids])
        if not selected.size:
            return sparse.csr_matrix((0, self.shape[1]), dtype=np.float32)
        numbers = np.searchsorted(self.offsets[1:], selected, side="right")
        pieces, indices = [], []
        for number in np.unique(numbers):
            where = np.flatnonzero(numbers == number)
            pieces.append(
                self._rows(self._load(number), selected[where] - self.offsets[number])
            )
            indices.append(where)
        return sparse.vstack(pieces, format="csr")[np.argsort(np.concatenate(indices))]

    def batches(self, y, epoch, batch_size):
        """同じエポック番号なら再開時も同じ順序。端数は次の分割へ繰り越す。"""
        rng = np.random.default_rng(epoch)
        order = rng.permutation(self.count)
        pending, labels = [], []
        filled = 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._load, order[0])
            for k, number in enumerate(order):
                parts = future.result()
                if k + 1 < len(order):
                    future = pool.submit(self._load, order[k + 1])
                lo, hi = self.offsets[number : number + 2]
                local = rng.permutation(hi - lo)
                start = 0
                while start < len(local):
                    rows = local[start : start + batch_size - filled]
                    pending.append(self._rows(parts, rows))
                    labels.append(y[self.ids[lo + rows]])
                    start += len(rows)
                    filled += len(rows)
                    if filled == batch_size or (
                        k + 1 == len(order) and start == len(local)
                    ):
                        yield (
                            pending[0]
                            if len(pending) == 1
                            else sparse.vstack(pending, format="csr")
                        ), np.concatenate(labels)
                        pending, labels = [], []
                        filled = 0
                del parts
