"""Seven hand shapes and an explicit screen-relative thumb decision."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THUMB = "Extended Thumb"
UNKNOWN = "Unknown"


def shape(code):
    return THUMB if code in ("G06", "G07") else code


def resolve(label, x, y):
    """Image y increases downwards. Require vertical dominance for thumb labels."""
    if label != THUMB:
        return label
    if not np.isfinite([x, y]).all() or abs(y) <= abs(x) + 1e-9:
        return UNKNOWN
    return "G06" if y < 0 else "G07"


class Hybrid:
    def fit(self, rows, codes):
        # The merged shape has twice the number of holds of each other shape.
        self.model = make_pipeline(StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000))
        self.model.fit(rows[:, :31], [shape(c) for c in codes])
        return self

    def predict(self, rows):
        shapes = self.model.predict(rows[:, :31])
        return np.array([resolve(s, *r[31:33]) for s, r in zip(shapes, rows)])
