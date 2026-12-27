import unittest
from unittest.mock import patch
import numpy as np
from scripts.thumb_sweep import rotate, sweep


class ThumbTests(unittest.TestCase):
    def test_screen_rotation(self):
        row = np.r_[np.arange(31), 0, -1]
        p = rotate(row, [0,90,180,270,360])
        np.testing.assert_allclose(p[:,-2:], [[0,-1],[1,0],[0,1],[-1,0],[0,-1]], atol=1e-12)
        np.testing.assert_array_equal(p[:,:31], np.tile(row[:31], (5,1)))

    def test_probes(self):
        def fixture(session):
            slots = {session+str(i): ("Left","1",f"G{i%8+1:02}") for i in range(32)}
            x = np.zeros((32,33))
            x[:,-2:] = [.6,-.8]
            x[6::8,-2:] = [-.6,.8]
            return ("P001",session,"normal"), slots, x
        with patch("scripts.thumb_sweep.load",side_effect=[fixture("A"),fixture("B")]):
            rows = sweep("a","b")
        self.assertEqual(len(rows),1200)
        for r in rows:
            if r["probe"] != "sweep":
                self.assertAlmostEqual(r["thumb_y"],0)
            self.assertAlmostEqual(sum(v for k,v in r.items() if k.startswith("p_")),1)
        self.assertAlmostEqual(np.ptp([r["p_G06"] for r in rows if r["dim"]==31]),0)
