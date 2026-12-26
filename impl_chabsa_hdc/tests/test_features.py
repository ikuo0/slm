"""逐次更新と正解ラベルの境界を検証する。"""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

from libs.features import Context, add_feature_options, run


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

    def test_thread_options(self):
        parser = argparse.ArgumentParser(exit_on_error=False)
        add_feature_options(parser)
        self.assertEqual(parser.parse_args([]).threads, 8)
        self.assertEqual(parser.parse_args(["--threds=12"]).threads, 12)
        self.assertEqual(parser.parse_args(["--threads=1"]).threads, 1)
        with self.assertRaises(argparse.ArgumentError):
            parser.parse_args(["--threds=0"])

    @patch("libs.features.physical_cores", return_value=2)
    def test_parallel_documents(self, _cores):
        docs = {"a": [1] * 32 + [4, 7, 4] * 100 + [2], "b": [1] * 32 + [8, 2]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokens = root / "tokens.json"
            tokens.write_text(json.dumps(dict(vocab=16, bos=1, eos=2, documents=docs)))
            for dim in (0, 17):
                for weight in ("inverse", "exp", "log"):
                    for threads in (1, 12):
                        stats = run(
                            tokens,
                            root / "x.npz",
                            root / "y.npy",
                            root / "basis.npz",
                            weight=weight,
                            hdc_dim=dim,
                            hdc_context_length=9,
                            threads=threads,
                        )
                        self.assertEqual(stats["threads"], min(threads, 2))
                        with np.load(root / "basis.npz") as basis:
                            vectors = basis["vectors"]
                        expected = []
                        labels = []
                        for ids in docs.values():
                            ctx = Context(vectors, ids[:32], weight, 9)
                            for token in ids[32:]:
                                expected.append(ctx.row())
                                labels.append(token)
                                ctx.add(token)
                        np.testing.assert_array_equal(
                            sparse.load_npz(root / "x.npz").toarray(), expected
                        )
                        np.testing.assert_array_equal(np.load(root / "y.npy"), labels)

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
            self.assertEqual(x.shape, (5, 64))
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
