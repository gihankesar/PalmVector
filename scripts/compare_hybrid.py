"""Run from the PalmVector root with python -m scripts.compare_hybrid."""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.evaluate_baseline import ROOT, load
from scripts.thumb_sweep import rotate, UP, DOWN
from palmvector.ml.thumb_hybrid import Hybrid, UNKNOWN, shape


def probes(slots, rows):
    for (trial, (hand, rep, code)), row in zip(slots.items(), rows):
        meta = trial, hand, rep, code
        yield (*meta, "recorded", code), row
        if code in (UP, DOWN):
            if np.linalg.norm(row[-2:]) < 1e-8:
                raise ValueError(f"Undefined direction in {trial}")
            opposite = DOWN if code == UP else UP
            yield (*meta, "reversed", opposite), rotate(row, [180])[0]
            for sign, name in [(1, "right"), (-1, "left")]:
                q = row.copy()
                q[-2:] = sign * np.linalg.norm(row[-2:]), 0
                yield (*meta, name, UNKNOWN), q


def compare(train, dev, out):
    a, ts, x = load(train)
    b, ds, z = load(dev)
    if a[:2] == b[:2] or ts.keys() & ds.keys():
        raise ValueError("Overlapping sessions or trials")
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Full three-model comparison needs projections for every hold")
    labels = [slot[2] for slot in ts.values()]
    info, points = zip(*probes(ds, z))
    points = np.stack(points)
    scenario = np.array([r[-2] for r in info])
    expected = np.array([r[-1] for r in info])
    preds = {}
    for n in (31, 33):
        baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        baseline.fit(x[:, :n], labels)
        preds[f"{n}D"] = baseline.predict(points[:, :n])
    hybrid = Hybrid().fit(x, labels)
    preds["hybrid"] = hybrid.predict(points)
    shapes = hybrid.model.predict(points[:, :31])
    print("Train", a, "Validation", b)
    print("Correct holds or synthetic probes (sideways target = Unknown)")
    print("Scenario      31D      33D   Hybrid")
    for name in ("recorded", "reversed", "right", "left"):
        m = scenario == name
        scores = [f"{np.sum(p[m] == expected[m])}/{m.sum()}" for p in preds.values()]
        print(f"{name:10}", *(f"{s:>7}" for s in scores))
    recorded = scenario == "recorded"
    good = sum(s == shape(c) for s, c in zip(shapes[recorded], expected[recorded]))
    print(f"Recorded shape accuracy: {good}/{recorded.sum()}")
    print("Recorded hybrid rejections:", np.sum(preds["hybrid"][recorded] == UNKNOWN))
    for i in np.flatnonzero(recorded & (preds["hybrid"] != expected)):
        print(*info[i][1:4], "->", preds["hybrid"][i], "shape:", shapes[i])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial","hand","round","source","scenario","expected",
                    "thumb_x","thumb_y","predicted_shape", *preds])
        for i, meta in enumerate(info):
            w.writerow([*meta,*points[i,-2:],shapes[i],*(p[i] for p in preds.values())])
    print("Saved", out)


if __name__ == "__main__":
    compare(ROOT/"P001_S05_normal_Left_Right_2.csv", ROOT/"P001_S06_normal_Left_Right_2.csv",
            Path("outputs/hybrid/comparison.csv"))
