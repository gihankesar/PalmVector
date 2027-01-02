import unittest
import numpy as np
from scripts.explain_thumb_errors import contributions, Hybrid, FEATURE_NAMES


class ScoreTests(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(12).normal(size=(32,33))
        self.model = Hybrid().fit(x,[f"G{i%8+1:02}" for i in range(32)]).model
        self.row = x[0]

    def test_score_difference(self):
        terms = contributions(self.model,self.row,"G02","Extended Thumb")
        scores = dict(zip(self.model.classes_,self.model.decision_function(self.row[None,:31])[0]))
        self.assertAlmostEqual(sum(terms.values()),scores["Extended Thumb"]-scores["G02"])
        self.assertEqual(set(terms),set(FEATURE_NAMES)|{"intercept"})

    def test_sign(self):
        a = contributions(self.model,self.row,"G05","G01")
        b = contributions(self.model,self.row,"G01","G05")
        for k in a:
            self.assertAlmostEqual(a[k],-b[k])

    def test_orientation_excluded(self):
        a = contributions(self.model,self.row,"G02","Extended Thumb")
        self.row[-2:] *= -1
        self.assertEqual(a,contributions(self.model,self.row,"G02","Extended Thumb"))
