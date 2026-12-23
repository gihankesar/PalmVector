import unittest
import numpy as np
from palmvector.geometry.anatomical import FEATURE_NAMES, anatomical_vector


def pose():
    points = [[0,0,0], [-.6,.5,0], [-1,1,.1], [-1.5,1.3,.2], [-2,1.4,.4]]
    for x in (-1,0,.5,1):
        points.extend([[x,2,0],[x,3,0],[x,4,0],[x,5,0]])
    return np.array(points, dtype=float)


class AnatomicalTests(unittest.TestCase):
    def test_schema_and_order(self):
        v = anatomical_vector(pose(), "Right")
        self.assertEqual(v.shape, (31,))
        self.assertEqual(len(FEATURE_NAMES), 31)
        self.assertEqual(len(set(FEATURE_NAMES)), 31)
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[:12], [0,1,0]*4)
        np.testing.assert_allclose(v[12:16], 0)
        np.testing.assert_allclose(v[16:24], 180)
        self.assertAlmostEqual(v[-1], .5)

    def test_perpendicular(self):
        p = pose()
        p[6:9] = p[5] + [[0,0,1],[0,0,2],[0,0,3]]
        v = anatomical_vector(p, "Right")
        np.testing.assert_allclose(v[:3], [0,0,1])
        self.assertTrue(np.isfinite(v).all())

    def test_unit_and_reflection(self):
        p = pose()
        p[6,2] = .4
        p[14,0] += .2
        a = anatomical_vector(p, "Right")
        b = anatomical_vector(p * [-1,1,1], "Left")
        np.testing.assert_allclose(np.linalg.norm(a[:12].reshape(4,3),axis=1), 1)
        np.testing.assert_allclose(a,b,atol=1e-5)

    def test_rotation_translation_scale(self):
        p = pose()
        p[10,2] = .2
        q = p[:,[1,2,0]] * 3 + [2,-4,7]
        np.testing.assert_allclose(anatomical_vector(p,"Right"),
                                   anatomical_vector(q,"Right"),atol=1e-5)

    def test_invalid(self):
        p = pose()
        self.assertIsNone(anatomical_vector(p,"Unknown"))
        self.assertIsNone(anatomical_vector(p[:,:2],"Right"))
        p[6] = p[5]
        self.assertIsNone(anatomical_vector(p,"Right"))
        p = pose()
        p[3] = p[2]
        self.assertIsNone(anatomical_vector(p,"Right"))

    def test_continuity_near_normal(self):
        p = pose()
        p[6] = p[5] + [.001,.001,1]
        a = anatomical_vector(p,"Right")
        p[6,0] -= .002
        b = anatomical_vector(p,"Right")
        self.assertLess(np.linalg.norm(a[:3]-b[:3]),.0021)
