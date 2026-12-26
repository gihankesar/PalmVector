import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts.build_dataset import build, select, FEATURE_NAMES, POSES, SCHEMA
from scripts.collect_guided import save


def sample():
    return [dict(phase="sample", sample_ms=str(i*80), status="ok", side="Right",
                 thumb_x="", thumb_y="", **dict.fromkeys(FEATURE_NAMES, "0.1"))
            for i in range(25)]


def meta(pose="G06", rep=1):
    return dict(participant="P001", session="S05", hand="Right", lighting="normal",
                round_id=rep, pose=pose, label=POSES[pose][0], acquisition_ms=90)


def trial():
    return [dict(**meta(), **r, decision="accepted", trial="abc", schema=SCHEMA) for r in sample()]


class DatasetTests(unittest.TestCase):
    def test_window(self):
        rows = trial()
        rows.insert(0, dict(rows[0], phase="acquisition", sample_ms="", status="missing"))
        selected = select(rows)
        self.assertEqual(len({r["sample_ms"] for r in selected}), 10)
        self.assertEqual(selected[-1]["sample_ms"], "1920")
        self.assertEqual(selected[0]["thumb_y"], "")
        self.assertEqual(selected[0]["shape"], "Extended Thumb")

    def test_quality(self):
        rows = trial()
        for r in rows[:6]:
            r["status"] = "missing"
        with self.assertRaises(ValueError):
            select(rows)

    def test_corrupt(self):
        for k, v in [(FEATURE_NAMES[0], "nan"), ("side", "Left"), ("trial", "xyz"),
                     ("sample_ms", "0"), ("thumb_x", "1")]:
            rows = trial()
            rows[1][k] = v
            with self.assertRaises(ValueError):
                select(rows)

    def test_collector_integration(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            args = root, "P001", "S05", ["Right"], 2
            save(root, meta(), sample(), "retake")
            save(root, dict(meta(), session="S04"), sample(), "accepted")
            with self.assertRaisesRegex(ValueError, "Missing"):
                build(*args)
            for rep in (1, 2):
                for pose in POSES:
                    save(root, meta(pose, rep), sample(), "accepted")
            result = build(*args)
            self.assertEqual(len(result), 160)
            self.assertEqual(len({r["shape"] for r in result}), 7)
            self.assertEqual(result, build(*args))
            save(root, meta(), sample(), "accepted")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                build(*args)
