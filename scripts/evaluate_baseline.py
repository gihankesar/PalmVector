"""Compare fixed logistic baselines on complete Day 6 exports, one prediction per hold."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.build_dataset import FEATURE_NAMES, SCHEMA, POSES

CODES = sorted(POSES)
ROOT = Path("datasets/prepared")


def load(path):
    groups = defaultdict(list)
    identities = set()
    slots = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            identities.add((r["participant"], r["session"], r["lighting"]))
            trial = r["trial"]
            slot = r["hand"], r["round_id"], r["pose"]
            if not trial or slots.setdefault(trial, slot) != slot:
                raise ValueError("missing or mixed trial ID")
            if (r["decision"] != "accepted" or r["schema"] != SCHEMA
                    or r["label"] != POSES[r["pose"]][0]):
                raise ValueError(f"invalid metadata in {trial}")
            groups[trial].append(r)
    expected = {(h, i, p) for h in ("Left", "Right") for i in ("1", "2") for p in CODES}
    if len(identities) != 1 or len(groups) != len(expected) or set(slots.values()) != expected:
        raise ValueError(f"{path} requires one complete session, both hands and two rounds")
    identity = identities.pop()
    if not all(identity):
        raise ValueError("empty session metadata")
    vectors = []
    for trial, rows in groups.items():
        times = {int(r["sample_ms"]) for r in rows}
        if len(rows) != 10 or len(times) != 10 or min(times) < 0 or max(times) >= 2000:
            raise ValueError(f"invalid sample times or count in {trial}")
        a = np.array([[float(r[k]) for k in FEATURE_NAMES] for r in rows])
        if not np.isfinite(a).all():
            raise ValueError(f"invalid features in {trial}")
        thumbs = [[float(r["thumb_x"]), float(r["thumb_y"])] for r in rows
                  if r["thumb_x"] or r["thumb_y"]]
        if not np.isfinite(thumbs).all():
            raise ValueError(f"invalid projection in {trial}")
        direction = np.median(thumbs, axis=0) if thumbs else [np.nan, np.nan]
        vectors.append(np.r_[np.median(a, axis=0), direction])
    return identity, slots, np.array(vectors)


def evaluate(train, dev):
    a, left, x = load(train)
    b, right, z = load(dev)
    if a[:2] == b[:2] or left.keys() & right.keys():
        raise ValueError("session or trial overlap")
    print("Training", a, "Validation", b)
    print("Same participant" if a[0] == b[0] else "Different participants")
    y = [slot[2] for slot in left.values()]
    truth = np.array([slot[2] for slot in right.values()])
    results = {}
    for n in (31, 33):
        if n == 33 and (np.isnan(x).any() or np.isnan(z).any()):
            print("Skipping 33D because a trial has no thumb projection")
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(x[:, :n], y)
        pred = model.predict(z[:, :n])
        results[n] = pred
        print(f"{n}D correct={(truth == pred).sum()}/{len(truth)} "
              f"accuracy={np.mean(truth == pred):.1%} macro-F1={f1_score(truth,pred,average='macro'):.3f}")
        print("Rows actual, columns predicted:", *CODES)
        print(confusion_matrix(truth, pred, labels=CODES))
        for (hand, rep, actual), guess in zip(right.values(), pred):
            if actual != guess:
                print(hand, "round", rep, actual, "->", guess)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=ROOT / "P001_S05_normal_Left_Right_2.csv")
    p.add_argument("--dev", type=Path, default=ROOT / "P001_S06_normal_Left_Right_2.csv")
    args = p.parse_args()
    try:
        evaluate(args.train, args.dev)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        p.error(str(exc))
