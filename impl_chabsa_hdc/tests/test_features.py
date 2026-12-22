"""逐次更新と正解ラベルの境界を検証する。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from libs.features import Context, run


class FeatureTest(unittest.TestCase):
    def test_inverse_weights_by_token_id(self) -> None:
        ctx = Context(np.ones((96, 1000), dtype=np.int8), [1] * 32, "inverse")
        # 32ずつ離れたIDも別の列に加算する。
        for token in (7, 39, 71):
            ctx.add(token)
        expected = np.zeros(96)
        expected[[7, 39, 71]] = [1 / 3, 1 / 2, 1]
        expected[1] = sum(1 / d for d in range(4, 33))
        np.testing.assert_allclose(ctx.row()[:96], expected)
        ctx.add(7)
        self.assertAlmostEqual(ctx.row()[7], 1 + 1 / 4)

    def test_rollover(self) -> None:
        rng = np.random.default_rng(99)
        vectors = rng.choice([-1, 1], size=(64, 1000)).astype(np.int8)
        ids = rng.integers(0, 64, 1033)
        ctx = Context(vectors, [1] * 32, "inverse")
        for n, token in enumerate(ids, 1):
            ctx.add(token)
            if n in (1, 32, 1000, 1001, 1033):
                expected = sum(
                    np.roll(vectors[t].astype(int), i)
                    for i, t in enumerate(ids[:n][::-1][:1000])
                )
                np.testing.assert_array_equal(ctx.state, expected)
        local = np.zeros(len(vectors))
        for d, token in enumerate(ids[::-1][:32], 1):
            local[token] += 1 / d
        np.testing.assert_allclose(ctx.row()[: len(vectors)], local)

    def test_independent_hdc_dimensions(self) -> None:
        rng = np.random.default_rng(21)
        for dim, length in [(4000, 1000), (7, 15), (17, 1)]:
            with self.subTest(dim=dim, length=length):
                vectors = rng.choice([-1, 1], size=(32, dim)).astype(np.int8)
                ids = rng.integers(0, len(vectors), size=length + 33)
                ctx = Context(vectors, [1] * 32, "inverse", length)
                for token in ids:
                    ctx.add(token)
                expected = np.sum(
                    [np.roll(vectors[t], i) for i, t in enumerate(ids[::-1][:length])],
                    axis=0,
                )
                np.testing.assert_array_equal(ctx.state, expected)
                self.assertEqual(ctx.row().shape, (32 + dim,))
                self.assertEqual(len(ctx.short), 32)

    def test_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokens = root / "tokens.json"
            tokens.write_text(
                json.dumps(
                    dict(
                        vocab=64,
                        bos=1,
                        eos=2,
                        documents={"a": [1] * 32 + [7, 8, 2], "b": [1] * 32 + [8, 2]},
                    )
                )
            )
            run(tokens, root / "x.npz", root / "y.npy", root / "basis.npz")
            x = sparse.load_npz(root / "x.npz")
            self.assertEqual(x.shape, (5, 1064))
            self.assertEqual(x[0].nnz, 1)
            self.assertEqual((x[0] != x[3]).nnz, 0)
            self.assertAlmostEqual(x[0, 1], sum(1 / d for d in range(1, 33)), places=5)
            self.assertEqual(x[1, 7], 1)
            self.assertEqual(x[1, 8], 0)
            np.testing.assert_array_equal(np.load(root / "y.npy"), [7, 8, 2, 8, 2])

    def test_zero_dimension(self) -> None:
        empty = Context(np.empty((64, 0), dtype=np.int8), [1] * 32, "inverse")
        full = Context(np.ones((64, 10), dtype=np.int8), [1] * 32, "inverse")
        for token in range(3, 64):
            empty.add(token)
            full.add(token)
            np.testing.assert_array_equal(empty.row(), full.row()[:64])
        self.assertEqual(len(empty.history), 0)
        self.assertEqual(empty.state.size, 0)
