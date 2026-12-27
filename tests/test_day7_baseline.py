import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_dataset import FIELDS, FEATURE_NAMES, POSES, SCHEMA
from scripts.evaluate_baseline import evaluate, load


class BaselineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def export(self, session, prefix=None, thumb=True):
        path = self.root / (session + ".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            for hand in ("Left", "Right"):
                for rep in (1, 2):
                    for j, code in enumerate(sorted(POSES)):
                        features = dict.fromkeys(FEATURE_NAMES, 0)
                        features[FEATURE_NAMES[j]] = 1
                        for i in range(10):
                            writer.writerow(dict(features, participant="P001", session=session,
                                lighting="normal", trial=f"{prefix or session}-{hand}-{rep}-{code}",
                                hand=hand, round_id=rep, pose=code, label=POSES[code][0],
                                decision="accepted", schema=SCHEMA, sample_ms=i*100,
                                thumb_x=0 if thumb else "", thumb_y=1 if thumb else ""))
        return path

    def test_both_models(self):
        a, b = self.export("S05"), self.export("S06")
        with redirect_stdout(io.StringIO()):
            result = evaluate(a, b)
        self.assertEqual(set(result), {31, 33})
        for pred in result.values():
            self.assertEqual(list(pred), sorted(POSES)*4)

    def test_overlap(self):
        a = self.export("S05")
        for b in [a, self.export("S06", prefix="S05")]:
            with self.assertRaisesRegex(ValueError, "overlap"):
                evaluate(a, b)

    def test_missing_projection(self):
        with redirect_stdout(io.StringIO()):
            result = evaluate(self.export("S05"), self.export("S06", thumb=False))
        self.assertEqual(set(result), {31})

    def test_incomplete(self):
        p = self.export("S05")
        p.write_text("\n".join(p.read_text().splitlines()[:-1]))
        with self.assertRaises(ValueError):
            load(p)
