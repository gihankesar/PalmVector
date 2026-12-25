import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scripts.collect_guided import measure, quality, save, FEATURE_NAMES


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.hand = SimpleNamespace(handedness="Right", image=np.zeros((21,3)), world=None)

    def test_missing_and_wrong_hand(self):
        self.assertEqual(measure([], "Left",640,480,0)["status"], "missing")
        self.assertEqual(measure([self.hand],"Left",640,480,1)["status"],"side_mismatch")

    @patch("scripts.collect_guided.anatomical_vector",return_value=None)
    def test_invalid(self, mock):
        self.assertEqual(measure([self.hand],"Right",640,480,0)["status"],"invalid_geometry")

    @patch("scripts.collect_guided.anatomical_vector",return_value=np.arange(31))
    def test_direction(self, mock):
        self.hand.image[2,1]=.2
        row = measure([self.hand],"Right",640,480,10)
        self.assertEqual(row["thumb_y"], -1)
        self.assertEqual(quality([row]*12,"G06"),(12,[]))
        self.assertTrue(quality([row]*12,"G07")[1])
        self.assertEqual(row[FEATURE_NAMES[-1]],30)

    @patch("scripts.collect_guided.anatomical_vector",return_value=np.arange(31))
    def test_short_projection_preserves_shape(self, mock):
        row = measure([self.hand],"Right",640,480,10)
        self.assertIsNone(row["thumb_y"])
        self.assertEqual(row["status"],"ok")

    def test_attempt_history(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [measure([], "Right",640,480,0)]
            paths = [save(Path(folder),dict(pose="G02"),rows,d) for d in ("retake","skipped")]
            self.assertNotEqual(*paths)
            with paths[0].open() as stream:
                item = next(csv.DictReader(stream))
            self.assertEqual(item["decision"],"retake")
            self.assertEqual(item["status"],"missing")
            self.assertNotIn("image",item)
