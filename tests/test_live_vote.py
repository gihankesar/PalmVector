import unittest

from palmvector.ml.stability import Filters
from scripts.live_hybrid import display_code


class LiveVoteTests(unittest.TestCase):
    def test_transient_and_reset(self):
        f = Filters()
        codes = ["G01"]*3 + ["G02", "Unavailable", "G01"]
        actual = [display_code(f, i*33, "Left", c, False) for i,c in enumerate(codes)]
        self.assertEqual(actual, ["Pending","Pending","G01","G01","Unavailable","Pending"])

    def test_raw(self):
        self.assertEqual(display_code(Filters(), 0, "Right", "G02", True), "G02")

    def test_hand_switch(self):
        f = Filters()
        for t in (0,33,66):
            display_code(f,t,"Right","G03",False)
        self.assertEqual(display_code(f,99,"Left","G03",False),"Pending")
