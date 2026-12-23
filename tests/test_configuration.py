import unittest
import numpy as np
from palmvector.geometry.configuration import BASES, extract_configuration


def pose():
    p = np.zeros((21, 3))
    for base, x in zip(BASES, [-1, 0, .5, 1]):
        p[base:base+4] = [(x, 2+i, 0) for i in range(4)]
    return p


class ConfigurationTests(unittest.TestCase):
    def test_straight(self):
        result = extract_configuration(pose(), "Right")
        np.testing.assert_allclose([result.elevation, result.lateral,
                                    result.compactness], 0)

    def test_angles_and_order(self):
        p = pose()
        for base, v in zip(BASES, [(1,1,0), (-1,1,0), (0,1,1), (0,1,-1)]):
            p[base+1:base+4] = p[base] + np.outer([1,2,3], v)
        r = extract_configuration(p, "Right")
        np.testing.assert_allclose(r.elevation, [0,0,45,-45])
        np.testing.assert_allclose(r.lateral, [45,-45,0,0])

    def test_fold(self):
        p = pose()
        p[6:9] = p[5] + [[0,1,0], [0,1,1], [0,0,1]]
        r = extract_configuration(p, "Right")
        self.assertAlmostEqual(r.compactness[0], 2/3)

    def test_perpendicular(self):
        p = pose()
        p[6] = p[5] + [0,0,1]
        r = extract_configuration(p, "Right")
        self.assertIsNone(r.lateral[0])
        self.assertEqual(r.elevation[0], 90)

    def test_reflection(self):
        p = pose()
        p[6] += [.25,0,1]
        a = extract_configuration(p, "Right")
        b = extract_configuration(p * [-1,1,1], "Left")
        self.assertEqual(a, b)
        self.assertGreater(a.elevation[0], 0)

    def test_rigid_transform_and_scale(self):
        p = pose()
        p[6] += [.25,0,1]
        q = np.array([[0,1,0],[0,0,1],[1,0,0]])
        a = extract_configuration(p, "Right")
        b = extract_configuration(3 * (p @ q) + [5,-8,2], "Right")
        for key in ("elevation", "lateral", "compactness"):
            np.testing.assert_allclose(getattr(a,key), getattr(b,key), atol=1e-10)

    def test_bad_inputs(self):
        p = pose()
        self.assertIsNone(extract_configuration(p, "Unknown"))
        self.assertIsNone(extract_configuration(p[:,:2], "Left"))
        p[6] = p[5]
        self.assertIsNone(extract_configuration(p, "Right"))
        p[6] = np.nan
        self.assertIsNone(extract_configuration(p, "Right"))
