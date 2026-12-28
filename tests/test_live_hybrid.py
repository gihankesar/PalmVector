import unittest
import numpy as np
from scripts.live_hybrid import predict, hit, FEATURE_NAMES, THUMB, UNKNOWN


class Model:
    classes_ = ["G01", THUMB]

    def predict_proba(self, x):
        assert x.shape == (1,31)
        return np.array([[.1,.9]])


class LiveTests(unittest.TestCase):
    def row(self, x, y):
        return dict(dict.fromkeys(FEATURE_NAMES,0),status="ok",thumb_x=x,thumb_y=y)

    def test_vertical(self):
        for sign, code in [(-1,"G06"),(1,"G07")]:
            self.assertEqual(predict(Model(),self.row(0,sign)),(THUMB,.9,code,"ok"))

    def test_sideways(self):
        for x in (-1,1):
            self.assertTrue(hit(UNKNOWN,*predict(Model(),self.row(x,0))[2:]))

    def test_missing_projection(self):
        self.assertFalse(hit(UNKNOWN,*predict(Model(),self.row(None,None))[2:]))

    def test_unavailable(self):
        for s in ("missing","side_mismatch","invalid_geometry"):
            self.assertEqual(predict(None,dict(status=s))[2],"Unavailable")

    def test_other_shape(self):
        model = Model()
        model.classes_ = [THUMB,"G02"]
        self.assertEqual(predict(model,self.row(None,None))[2],"G02")
