import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from gen10 import runner as baseline
from gen11 import model as m
from gen11 import runner as g


class Gen11Test(unittest.TestCase):
    def test_windows(self):
        ids = tf.constant([63, 62] + list(range(3, 40)))
        lengths = tf.constant([0, 1] + list(range(37)))
        x = m.recent_ids(ids, lengths, 1, tf.constant([2, 3, 34, 35]))
        np.testing.assert_array_equal(x[0], [1]*32)
        np.testing.assert_array_equal(x[1], [1]*31+[3])
        np.testing.assert_array_equal(x[2], range(3,35))
        np.testing.assert_array_equal(x[3], range(4,36))

    def test_gen10_past_exact(self):
        past = tf.random.stateless_normal([4, m.K], seed=[2,3], dtype=tf.float16)
        codes, scales = m.quantize(past)
        x = tf.concat([tf.ones_like(past), past], 1)
        original, factors = baseline.quantize(x)
        np.testing.assert_array_equal(original[:, m.K:], codes)
        np.testing.assert_array_equal(factors[:, m.GROUPS:], scales)
        length = tf.constant([[0],[1],[128],[6500]])
        ref = baseline.Restore()(dict(features=original, scales=factors, length=length))
        np.testing.assert_array_equal(m.PastRatio()([codes, scales, length]), ref[:, m.K:])

    def test_cache_matches_generation(self):
        # Synthetic projection with a reduced output width, no corpus or checkpoints.
        basis = tf.cast(tf.random.stateless_normal([m.V, 128], [1,2]), tf.float16)
        with patch.multiple(m, K=128, GROUPS=1):
            ids = tf.constant([6, 2]+[3,4,5]*12+[2])
            lengths = tf.constant([0,1]+list(range(37)))
            for n in [0, 1, 32, 33, 36]:
                expected = m.features(ids, lengths, 1, tf.constant([n+2]), basis)
                actual = m.generation_features(ids[None,2:2+n], 1, basis)
                for key in expected:
                    np.testing.assert_array_equal(expected[key], actual[key])
                self.assertEqual(bool(tf.reduce_any(actual['codes'] != 0)), n > 32)

    def test_record(self):
        x = dict(recent=tf.constant([[1]*31+[24575], [7]*32]),
                 codes=tf.zeros([2,m.K], tf.int8), scales=tf.ones([2,m.GROUPS]),
                 length=tf.constant([[1],[4000]]))
        labels = tf.constant([2, 24575])
        packed = m.pack(x, labels).numpy()
        self.assertEqual(packed.shape, (2,4296))
        decoded, y = m.decode(tf.constant([r.tobytes() for r in packed]))
        for key in x:
            np.testing.assert_array_equal(x[key], decoded[key])
        np.testing.assert_array_equal(y, labels)

    def test_model_roundtrip(self):
        model = m.build(vocab=64)
        self.assertEqual(model.get_layer('combined').output.shape[-1], 4358)
        self.assertEqual(len([x for x in model.layers if isinstance(
            x, tf.keras.layers.MultiHeadAttention)]), 2)
        x = dict(recent=tf.constant([[1]*32, [3,4]*16]),
                 codes=tf.zeros([2,m.K], tf.int8), scales=tf.ones([2,m.GROUPS]),
                 length=tf.constant([[0],[32]]))
        out = model(x, training=False)
        self.assertEqual(out.shape, (2,64))
        self.assertTrue(np.isfinite(out.numpy()).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.keras'
            model.save(path)
            loaded = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(loaded(x, training=False), out, atol=1e-6)

    def test_eos(self):
        class Codec:
            def eos_id(self):
                return 2

            def bos_id(self):
                return 1

            def decode(self, tokens):
                return str(tokens)
        def predict(history):
            return tf.tile(tf.constant([[-50.,100.,50.,-50.]]), [tf.shape(history)[0],1])
        rows, stats = g.generate(predict, Codec(), 3, 4)
        self.assertEqual(stats['eos'], 3)
        self.assertTrue(all(r['tokens']==0 for r in rows))

    def test_dataset_and_equal_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root/'baseline'/'INT8'
            ref.mkdir(parents=True)
            (root/'valid').mkdir()
            with patch.multiple(g, ROOT=root, CACHE=root, BASE=ref.parent, SMOKE=False, EPOCHS=2):
                x = dict(recent=tf.ones([3,32], tf.int32), codes=tf.zeros([3,m.K],tf.int8),
                         scales=tf.zeros([3,m.GROUPS]), length=tf.zeros([3,1],tf.int32))
                m.pack(x, tf.constant([1,5,2])).numpy().tofile(root/'valid'/'000.bin')
                cache = dict(counts=dict(valid=3), bytes=3*m.RECORD_BYTES)
                g.write(root/'cache.json', cache)
                self.assertEqual([y.numpy().tolist() for _,y in g.dataset('valid',2)], [[1,5],[2]])
                g.write(ref.parent/'settings.json',dict(batch=4096))
                for folder,seconds in [(root,200),(ref,150)]:
                    (folder/'history.csv').write_text(
                        f'epoch,seconds,val_accuracy\n0,{seconds},0.12\n1,{seconds},0.17\n')
                    g.write(folder/'result.json',dict(cache=cache, epochs=2, median_tokens_s=50,
                                                      final_val_accuracy=.17))
                    g.write(folder/'sampling_summary.json',dict(articles=100))
                g.summary()
                last = g.read(root/'summary.json')['equal_time_excluding_save'][-1]
                self.assertEqual(last['gen10']['epoch'],1)
                self.assertEqual(last['gen11']['epoch'],0)
