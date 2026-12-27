import argparse
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from libs.features import add_feature_options, run
from libs.features.gen4 import load_matrix
from libs.model import _inference


class Gen4Test(unittest.TestCase):
    @patch("tensorflow.keras.models.load_model")
    def test_patterns(self, load):
        parser = argparse.ArgumentParser()
        add_feature_options(parser)
        prefix = [1] * 32
        tokens = [3, 4, 3, 5] * 65
        docs = {"a": prefix + tokens + [2], "b": prefix + [5, 2]}
        codec = Mock()
        codec.bos_id.return_value = 1
        with tempfile.TemporaryDirectory() as tmp:
            src, x, y, basis = [
                Path(tmp) / f for f in ("tokens.json", "x.npz", "y.npy", "basis.npz")
            ]
            for vocab, recent, past in itertools.product(
                (8, 16), *[("sum", "hdc", "rp")] * 2
            ):
                with self.subTest(vocab=vocab, recent=recent, past=past):
                    src.write_text(
                        json.dumps(dict(vocab=vocab, bos=1, eos=2, documents=docs))
                    )
                    args = parser.parse_args(
                        [
                            "--recent-feature",
                            recent,
                            "--past-feature",
                            past,
                            "--hdc-dim",
                            "7",
                            "--projection-dim",
                            "9",
                        ]
                    )
                    stats = run(src, x, y, basis, **vars(args))
                    np.testing.assert_array_equal(np.load(y), tokens + [2, 5, 2])
                    with np.load(basis) as saved:
                        vectors, projection = saved["vectors"], saved["projection"]

                    def expected(method, ids, old):
                        if method == "hdc":
                            return np.sign(
                                sum(
                                    (
                                        np.roll(vectors[t].astype(int), i)
                                        for i, t in enumerate(ids)
                                    ),
                                    np.zeros(7),
                                )
                            )
                        d = np.arange(len(ids))
                        w = 0.02 + 0.98 / (1 + d / 32) ** 2 if old else 1 / (1 + d)
                        counts = np.bincount(ids, weights=w, minlength=vocab)
                        return counts if method == "sum" else counts @ projection

                    matrix = load_matrix(x)
                    self.assertEqual(matrix.shape, (263, stats["dimensions"]))
                    rows = matrix[[260, 0, 32, 33, 261, 255, 256]].toarray()
                    for row, n in zip(rows, [260, 0, 32, 33, 0, 255, 256]):
                        history = (prefix + tokens[:n])[::-1]
                        want = np.concatenate(
                            [
                                expected(recent, history[:32], False),
                                expected(past, history[32:n], True),
                            ]
                        )
                        np.testing.assert_allclose(row, want, atol=1e-5)
                        make, _ = _inference(
                            Path("mock"), basis, codec, prefix + tokens[:n]
                        )
                        np.testing.assert_array_equal(make().row(), row)
                    del matrix

                    args.joint_l2 = True
                    run(src, x, y, basis, **vars(args))
                    combined = load_matrix(x)[[260, 0, 32, 33, 261, 255, 256]].toarray()
                    norms = np.linalg.norm(rows, axis=1, keepdims=True)
                    np.testing.assert_allclose(
                        combined, rows / np.where(norms == 0, 1, norms), atol=1e-6
                    )
                    make, _ = _inference(Path("mock"), basis, codec, prefix + tokens)
                    np.testing.assert_array_equal(make().row(), combined[0])
                    args.joint_l2 = False

                    # 本試験と同じ設定で全18パターンを再計算する。
                    args.recent_normalize = "none" if recent == "sum" else "l2"
                    if past == "sum":
                        args.past_transform = "log1p"
                        args.past_transform_factor = 0.5
                    else:
                        args.past_normalize = "l2"
                        args.past_normalize_factor = 0.5
                    run(src, x, y, basis, **vars(args))
                    split = {"sum": vocab, "hdc": 7, "rp": 9}[recent]
                    expected_rows = rows.copy()
                    for block, factor in [
                        (expected_rows[:, :split], 1),
                        (expected_rows[:, split:], 0.5),
                    ]:
                        if factor == 1 and recent == "sum":
                            continue
                        if factor == 0.5 and past == "sum":
                            block[:] = np.log1p(block) * factor
                            continue
                        lengths = np.linalg.norm(block, axis=1, keepdims=True)
                        block /= np.where(lengths == 0, 1, lengths)
                        block *= factor
                    actual = load_matrix(x)[[260, 0, 32, 33, 261, 255, 256]].toarray()
                    np.testing.assert_allclose(actual, expected_rows, atol=1e-6)
                    make, _ = _inference(Path("mock"), basis, codec, prefix + tokens)
                    np.testing.assert_array_equal(make().row(), actual[0])

    def test_two_stage_processing(self):
        from libs.features.gen4 import SplitContext

        parser = argparse.ArgumentParser()
        add_feature_options(parser)
        with tempfile.TemporaryDirectory() as tmp:
            src, x, y, basis = [
                Path(tmp) / f for f in ("tokens.json", "x.npz", "y.npy", "basis.npz")
            ]
            tokens = [3, 4, 3, 6, 5]
            src.write_text(
                json.dumps(
                    dict(
                        vocab=8, bos=1, eos=2, documents={"a": [1] * 32 + tokens + [2]}
                    )
                )
            )

            def build(flags):
                args = parser.parse_args(
                    (
                        "--recent-length 2 --hdc-dim 11 --projection-dim 9 " + flags
                    ).split()
                )
                run(src, x, y, basis, **vars(args))
                rows = load_matrix(x)[:].toarray()
                with np.load(basis) as saved:
                    ctx = SplitContext(
                        saved["vectors"],
                        saved["projection"],
                        json.loads(str(saved["split"])),
                    )
                for row, tok in zip(rows, tokens + [2]):
                    np.testing.assert_array_equal(ctx.row(), row)
                    ctx.add(tok)
                return rows

            for method in ("sum", "rp", "hdc"):
                common = f"--recent-feature {method} --past-feature {method}"
                raw = build(common)
                recent, past = np.split(raw, 2, axis=1)

                def norm(a):
                    d = np.linalg.norm(a, axis=1, keepdims=True)
                    return a / np.where(d == 0, 1, d)

                def peak(a):
                    d = np.abs(a).max(axis=1, keepdims=True)
                    return a / np.where(d == 0, 1, d)

                def check(flags, r, p):
                    rows = build(common + " " + flags)
                    np.testing.assert_allclose(rows, np.hstack([r, p]), atol=1e-6)
                    np.testing.assert_array_equal(rows[:3, p.shape[1] :], 0)

                check(
                    "--recent-normalize-factor 0.5 --recent-transform-factor 0.5 --past-normalize-factor 0.2 --past-transform-factor 0",
                    recent * 0.25,
                    past * 0,
                )
                check(
                    "--recent-normalize max --recent-transform l2 --past-normalize l2 --past-transform max",
                    norm(peak(recent)),
                    peak(norm(past)),
                )
                check(
                    "--recent-transform l2 --past-normalize l2",
                    norm(recent),
                    norm(past),
                )
                if method == "sum":
                    check(
                        "--recent-normalize log1p --recent-transform max --past-normalize max --past-normalize-factor 0.5 --past-transform log1p --past-transform-factor 2",
                        peak(np.log1p(recent)),
                        2 * np.log1p(0.5 * peak(past)),
                    )
                    check(
                        "--recent-normalize-factor 0.5 --recent-transform log1p --past-normalize log1p --past-transform l2",
                        np.log1p(recent * 0.5),
                        norm(np.log1p(past)),
                    )
                else:
                    for side in ("recent", "past"):
                        for stage in ("normalize", "transform"):
                            with self.assertRaisesRegex(ValueError, "sum"):
                                build(f"{common} --{side}-{stage} log1p")
            for flags in (
                "--recent-transform-factor -1",
                "--past-normalize-factor nan",
                "--joint-l2 --past-transform l2",
            ):
                with self.assertRaises(ValueError):
                    build(common + " " + flags)

    def test_legacy_steps(self):
        from libs.features.gen4 import process_row, processing_steps

        row = np.array([0, 1, 3], dtype=np.float32)
        for config, expected in [
            ({}, row),
            (dict(past_factor=0.5), row * 0.5),
            (dict(past_max_normalize=True, past_factor=0.5), row / 6),
            (
                dict(past_normalize="max", past_transform="log1p", past_factor=0.5),
                np.log1p(row) / np.log(4) * 0.5,
            ),
        ]:
            np.testing.assert_allclose(
                process_row(row.copy(), processing_steps(config, "past")),
                expected,
                atol=1e-6,
            )
