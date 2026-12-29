import unittest
from scripts.check_transitions import sustained, PLAN


def check(times, codes):
    rows = [dict(cue_ms=t,gap_ms=t-(times[i-1] if i else t),raw=codes[i])
            for i,t in enumerate(times)]
    return sustained(rows,"raw","B")


class TransitionTests(unittest.TestCase):
    def test_brief_hit(self):
        self.assertEqual(check([0,80,130,230,310],"BABBB"),130)

    def test_gap(self):
        self.assertIsNone(check([0,100,350,410],"BBBB"))

    def test_threshold(self):
        self.assertEqual(check([0,100,250],"ABB"),100)

    def test_plan(self):
        self.assertEqual((len(PLAN),len(set(PLAN)),PLAN[0],PLAN[-1]),(9,8,"G01","G01"))
