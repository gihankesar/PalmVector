import unittest
import numpy as np
from scripts.live_hybrid import panel
from scripts.check_sideways import summarize


class PanelTests(unittest.TestCase):
    def test_keeps_image(self):
        frame = np.full((480,640,3), 140, dtype=np.uint8)
        result = panel(frame, "Open Palm", "Shape", "30 FPS", "Q exit")
        np.testing.assert_array_equal(result[:480], frame)
        self.assertGreater(result[480:].max(), 200)

    def test_breakdown(self):
        rows = [dict(cue="SIDEWAYS",requested_hand="Right",reason=r,
                     shape="Extended Thumb",prediction="Unknown")
                for r in ("projection_missing","sideways")]
        self.assertEqual(len(summarize(rows)),2)
