import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from libs.features import run
from libs.features.gen4 import load_matrix
from libs.model import _training_batches


class ShardsTest(unittest.TestCase):
    def test_balanced_shards_and_epoch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokens = root / "tokens.json"
            docs = {
                str(i): [1] * 32 + [3 + i % 6, 4, 6, 3, 5, 7, 2] for i in range(611)
            }
            tokens.write_text(json.dumps(dict(vocab=10, bos=1, eos=2, documents=docs)))

            def build(name, count):
                index = root / (name + ".npz")
                stats = run(
                    tokens,
                    index,
                    root / (name + ".npy"),
                    root / (name + ".basis.npz"),
                    recent_feature="sum",
                    past_feature="hdc",
                    hdc_dim=13,
                    recent_length=2,
                    past_normalize="l2",
                    past_normalize_factor=0.5,
                    feature_shards=count,
                )
                self.assertEqual(stats["feature_shards"], count)
                return load_matrix(index), np.load(root / (name + ".npy"))

            old, labels = build("old", 1)
            x, y = build("shards", 100)
            self.assertEqual(len(list(root.glob("shards.part-*.bin"))), 100)
            np.testing.assert_array_equal(labels, y)
            self.assertEqual(np.ptp(np.diff(x.offsets)), 1)
            self.assertFalse(np.array_equal(x.ids, np.arange(len(y))))
            expected = old[:].toarray()
            np.testing.assert_array_equal(x[:].toarray(), expected)

            def epoch(number):
                seen = []
                with patch.object(x, "_load", wraps=x._load) as read:
                    for features, ids in _training_batches(
                        x, np.arange(len(y)), number, 127
                    ):
                        np.testing.assert_array_equal(features.toarray(), expected[ids])
                        seen.append(ids)
                    self.assertEqual(read.call_count, 100)
                self.assertEqual(
                    [len(s) for s in seen], [127] * (len(y) // 127) + [len(y) % 127]
                )
                ids = np.concatenate(seen)
                np.testing.assert_array_equal(np.sort(ids), np.arange(len(y)))
                return ids

            first = epoch(0)
            np.testing.assert_array_equal(first, epoch(0))
            self.assertFalse(np.array_equal(first, epoch(1)))
