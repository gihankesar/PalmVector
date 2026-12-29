import unittest
from palmvector.ml.stability import Filters, PENDING


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.f = Filters()
        for t in range(0,161,40):
            self.f.update(t,"Right","G01")

    def test_single_glitch(self):
        out = self.f.update(200,"Right","G02")
        self.assertEqual([out[m] for m in ("vote5","ema100","hold120")],["G01"]*3)

    def test_change(self):
        for t in range(200,321,40):
            out = self.f.update(t,"Right","G02")
        self.assertEqual(set(out.values()),{"G02"})

    def test_invalid_clears(self):
        for code in ("Unknown","Unavailable"):
            self.assertEqual(set(self.f.update(200,"Right",code).values()),{code})
            self.assertEqual(self.f.update(230,"Right","G01")["hold120"],PENDING)

    def test_time_gap(self):
        self.assertEqual(self.f.update(400,"Right","G02")["vote5"],PENDING)

    def test_hand_change(self):
        self.assertEqual(self.f.update(180,"Left","G01")["hold120"],PENDING)
