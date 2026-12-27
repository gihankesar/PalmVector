import unittest
import numpy as np
from palmvector.ml.thumb_hybrid import Hybrid, shape, resolve, THUMB, UNKNOWN
from scripts.compare_hybrid import probes


class HybridTests(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(resolve(THUMB,.2,-.9),"G06")
        self.assertEqual(resolve(THUMB,-.2,.9),"G07")

    def test_rejection(self):
        for x,y in [(1,0),(-1,0),(0,0),(.7,-.7),(.9,.3),(np.nan,1)]:
            self.assertEqual(resolve(THUMB,x,y),UNKNOWN)

    def test_other_shapes(self):
        for c in ("G01","G02","G03","G04","G05","G08"):
            self.assertEqual(resolve(shape(c),np.nan,np.nan),c)

    def test_fit(self):
        x = np.zeros((8,33))
        for i in range(8):
            x[i,5 if i==6 else i] = 1
        x[5:7,32] = [-1,1]
        codes = [f"G0{i}" for i in range(1,9)]
        model = Hybrid().fit(x,codes)
        self.assertEqual(len(model.model.classes_),7)
        np.testing.assert_array_equal(model.predict(x),codes)
        x[5:7,-2:] = [1,0]
        np.testing.assert_array_equal(model.predict(x)[5:7],[UNKNOWN]*2)

    def test_probe_geometry(self):
        row = np.r_[np.arange(31), .3, -.4]
        items = list(probes({"a":("Left","1","G06")},[row]))
        self.assertEqual([m[-1] for m,q in items],["G06","G07",UNKNOWN,UNKNOWN])
        for m,q in items:
            np.testing.assert_array_equal(row[:31],q[:31])
            self.assertAlmostEqual(np.linalg.norm(q[-2:]),.5)
