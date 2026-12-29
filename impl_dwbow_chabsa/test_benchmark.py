import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import folds, generation, predict, summarize
from features import save


class BenchmarkTest(unittest.TestCase):
    def test_folds(self):
        keys = [str(i) for i in range(230)]
        splits = folds(keys)
        self.assertEqual(splits, folds(keys))
        tests = []
        for split in splits.values():
            self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [161, 23, 46])
            self.assertCountEqual(split["train"] + split["val"] + split["test"], keys)
            tests.extend(split["test"])
        self.assertCountEqual(tests, keys)

    def test_warmup_resets_per_document(self):
        rows = [dict(position=i, relative_position=i/11, target_rank=1 if i >= 10 else 2,
                     target_probability=0.5, loss=np.log(2)) for i in range(12)] * 2
        groups = {(g["group"], g["start"]): g for g in summarize(rows)}
        self.assertEqual(groups["position", 0]["count"], 2)
        self.assertEqual(groups["all", 0]["count"], 24)
        self.assertEqual(groups["main", 10]["count"], 4)
        self.assertEqual(groups["main", 10]["accuracy"], 1)
        self.assertAlmostEqual(groups["main", 10]["perplexity"], 2)

    def test_predict_across_batches(self):
        data = [(np.array([[.5, .5], [.2, .8]]), np.array([1, 1])),
                (np.array([[.3, .7]]), np.array([0]))]
        rows = list(predict(lambda x, training: x, data, ["a", "b"],
                            {"a": [0, 1], "b": [1, 3]}))
        self.assertEqual([r["position"] for r in rows], [0, 0, 1])
        self.assertEqual([r["target_rank"] for r in rows], [2, 1, 2])

    def test_generation_uses_own_output(self):
        class Codec:
            def decode(self, ids):
                return "".join(map(str, ids))

        calls = []

        def model(x, training):
            calls.append(x.copy())
            return np.eye(6)[[5 if len(calls) == 1 else 2]]

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fold_01"
            folder.mkdir()
            (folder.parent / "shared").mkdir()
            save(folder.parent / "shared/texts.json", {"a": "3\n4"})
            generation(model, Codec(), {"a": [3, 4]}, dict(vocab=6, bos=1, eos=2,
                       dtype="float32"), "both", folder, 5)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][0, 4], 0)
            self.assertEqual(calls[1][0, 5], 1)
            lines = (folder / "generation.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[1:4], ["3 | 4", "-" * 80, "35"])
