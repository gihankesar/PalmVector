import unittest
import sys
import numpy as np
from scripts.trace_geometry import diagnose


class TraceTests(unittest.TestCase):
    def test_collapsed(self):
        old = sys.gettrace()
        self.assertIn("collapsed palm",diagnose(np.zeros((21,3)),"Right"))
        self.assertIs(old,sys.gettrace())

    def test_short_segment(self):
        p = np.zeros((21,3))
        for base, x in zip((1,5,9,13,17),(-2,-1,0,.5,1)):
            p[base:base+4,0] = x
            p[base:base+4,1] = [1,2,3,4]
        self.assertEqual(diagnose(p,"Right"),"valid on replay")
        p[8] = p[7]
        self.assertIn("7-8",diagnose(p,"Right"))
