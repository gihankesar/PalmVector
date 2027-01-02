import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from scripts.cross_participant import collect, vector, FEATURE_NAMES
from scripts.collect_guided import save
import numpy as np


class CrossTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.meta = dict(participant="P002",session="S01",hand="Right",lighting="normal",
                         round_id=1,pose="G01",label="Open Palm",acquisition_ms=0)
        self.rows = [dict.fromkeys(FEATURE_NAMES,0.0) | dict(phase="sample",status="ok",
                     side="Right",sample_ms=i*80,thumb_x="",thumb_y="") for i in range(25)]

    def test_no_projection(self):
        self.assertTrue(np.isnan(vector(self.rows)[-2:]).all())

    def test_retake(self):
        save(self.root,self.meta,self.rows,"retake")
        save(self.root,self.meta,self.rows,"accepted")
        a,c = collect(self.root,[])
        self.assertEqual((len(a),sum(c.values())),(1,2))

    def test_duplicate(self):
        for _ in range(2):
            save(self.root,self.meta,self.rows,"accepted")
        with self.assertRaises(ValueError):
            collect(self.root,[])

    def test_overlap(self):
        p = save(self.root,self.meta,self.rows,"accepted")
        with self.assertRaises(ValueError):
            collect(self.root,[p.stem])

    def test_wrong_person(self):
        save(self.root,dict(self.meta,participant="P001"),self.rows,"accepted")
        self.assertFalse(collect(self.root,[])[0])
