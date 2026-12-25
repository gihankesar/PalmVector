import unittest
from scripts.collect_acquired import phase, review


class AcquisitionTests(unittest.TestCase):
    def test_previous_delay(self):
        self.assertEqual(phase(1759, None, False), ("acquisition", None))
        self.assertEqual(phase(1811, None, True), ("sample", 1811))
        self.assertEqual(phase(3810, 1811, False), ("sample", 1811))
        self.assertEqual(phase(3811, 1811, True), ("done", 1811))

    def test_timeout(self):
        self.assertEqual(phase(5000, None, True), ("timeout", None))
        self.assertTrue(review([dict(phase="acquisition")], "G02")[2])

    def test_quality(self):
        ok = dict(phase="sample",status="ok")
        missed = dict(phase="sample",status="missing")
        wait = dict(phase="acquisition",status="missing")
        self.assertTrue(review([wait]*26+[ok]*6,"G02")[2])
        self.assertTrue(review([ok]*20+[missed]*6,"G02")[2])
        self.assertEqual(review([wait]*26+[ok]*20+[missed]*5,"G02"), (20,25,[]))
