import unittest
import numpy as np

from tos import encode, pool, symbol_basis, windows


class TestTOS(unittest.TestCase):
    def test_basis(self):
        v, count = np.unique(symbol_basis(4096), return_counts=True)
        np.testing.assert_array_equal(v, 2**np.arange(8))
        np.testing.assert_array_equal(count, 512)

    def test_direction(self):
        np.testing.assert_allclose(pool(np.array([1.,8.,8.,1.])), [17/3,10/3])

    def test_causality(self):
        w = windows([0,1,2], np.array([128,64,32]))
        z = encode(w)
        self.assertEqual(z.shape, (4,896))
        np.testing.assert_array_equal(z[0], 0)
        np.testing.assert_allclose(z[1,[511,767,895]], [2/3,4/9,8/27])
        self.assertEqual(w[2,-1],64)
        np.testing.assert_array_equal(windows(np.arange(1025),np.arange(1025))[-1], np.arange(1,1025))

    def test_recent_only_generator(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from run_benchmark import generator, read
        from run import components
        from features import save
        from tos import prepare

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            root = Path(tmp) / "out"
            (source / "all").mkdir(parents=True)
            save(source / "metadata.json", dict(window=32, vocab=8, dtype="float16", bos=1, eos=2))
            save(source / "all/offsets.json", {"doc": [0, 35]})
            for name in ("tokenizer.model", "folds.json", "texts.json"):
                (source / name).touch()
            ids = [3] + [4]*32 + [5, 2]
            np.save(source / "all/targets.npy", ids)
            np.save(source / "all/recent.npy", np.zeros((35,8)))
            prepare(source, root, recent_only=True, scale=0.5)
            self.assertFalse((root / "all/history.npy").exists())
            parts = components(read(root / "metadata.json"), "dwbowtos")
            self.assertEqual(parts, [("recent",8),("tos",896)])
            x = generator(root)([ids[:33]])[0]
            self.assertEqual(x[3], 0)
            expected = encode(windows(ids[:33], symbol_basis(8))[-1])*0.5
            np.testing.assert_array_equal(x[8:], expected.astype("f2"))
            np.testing.assert_array_equal(x[8:], np.load(root / "all/tos.npy")[33])

    def test_window_256(self):
        ids = np.arange(257)
        w = windows(ids, ids + 1, 256)
        np.testing.assert_array_equal(w[-1], np.arange(2, 258))
        z = encode(w)
        self.assertEqual(z.shape, (258, 192))
        np.testing.assert_array_equal(z[0], 0)
        np.testing.assert_allclose(z[1, [127, 191]] * 128, [2/3, 4/9])
        old = encode(windows(ids, ids + 1))
        np.testing.assert_array_equal(z, np.c_[old[:,384:512], old[:,704:768]])

    def test_negative_padding(self):
        basis = np.full(256, 128)
        w = windows(np.arange(256), basis, 256, padding=-1.0)
        z = encode(w) * 0.5
        np.testing.assert_array_equal(z[0], -0.5)
        np.testing.assert_allclose(z[1, [127, 191]], [1/6, -1/18])
        np.testing.assert_array_equal(z[-1], 0.5)
