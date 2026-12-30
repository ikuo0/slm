import unittest
import numpy as np
from data import representations, bands
from sequence import positions, history, doc_split


class TestProbes(unittest.TestCase):
    def test_normalization(self):
        table=np.arange(27,dtype=np.float32).reshape(3,9)
        table[0,3:]=0
        r=representations(table)
        self.assertEqual([x.shape[1] for x in r.values()],[3,6,9,9,9])
        np.testing.assert_allclose(np.linalg.norm(r["R04"],axis=-1),1,rtol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(r["R05"].reshape(3,3,3),axis=-1),
                                   [[1,0,0],[1,1,1],[1,1,1]],rtol=1e-6)

    def test_frequency(self):
        freq=np.arange(100)
        b=bands(freq)
        self.assertEqual(list(b["unused"]),[0])
        self.assertEqual(list(b["0-1%"]),[99])
        self.assertEqual(sum(len(v) for k,v in b.items() if "%" in k),100)

    def test_document_boundary(self):
        ids=np.r_[np.arange(36),np.arange(36),np.arange(40),np.arange(41)]
        offsets=np.array([0,36,72,112,153])
        train,test=doc_split(ids,offsets)
        self.assertEqual(0 in train,1 in train)
        self.assertFalse(set(train)&set(test))
        pos=positions(offsets,[1],100)
        self.assertEqual(sorted(pos),[68,69,70,71])
        table=np.eye(41)
        window=history(ids,pos,table).reshape(4,32,-1).argmax(-1)
        for delta in (-1,-2,-8):
            np.testing.assert_array_equal(window[:,delta],ids[pos+delta])
        np.testing.assert_array_equal(window[0],np.arange(32))
