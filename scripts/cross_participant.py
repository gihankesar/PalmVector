"""P002 development evaluation, using the desktop training set and trial medians."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from scripts.build_dataset import select, FEATURE_NAMES, POSES
from scripts.evaluate_baseline import load, ROOT
from palmvector.ml.thumb_hybrid import Hybrid, UNKNOWN

TRAIN = ROOT / "P001_S05_normal_Left_Right_2.csv"
TARGET = ("P002","S01","normal")
PLAN = [(hand, str(rep), pose) for hand in ("Right","Left")
        for rep in (1,2) for pose in sorted(POSES)]


def vector(rows):
    a = np.asarray([[float(r[k]) for k in FEATURE_NAMES] for r in rows])
    thumb = [[float(r["thumb_x"]),float(r["thumb_y"])] for r in rows if r["thumb_x"]]
    direction = np.median(thumb,axis=0) if thumb else [np.nan,np.nan]
    return np.r_[np.median(a,axis=0),direction]


def collect(root, training_ids):
    seen = set(training_ids)
    accepted, attempts = {}, Counter()
    for path in sorted(root.glob("*.csv")):
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Empty file {path}")
        r = rows[0]
        if (r["participant"],r["session"],r["lighting"]) != TARGET:
            continue
        key = r["hand"], r["round_id"], r["pose"]
        if key not in PLAN or not r["trial"] or r["trial"] in seen:
            raise ValueError(f"Unexpected slot or repeated trial in {path}")
        seen.add(r["trial"])
        selected = select(rows)
        attempts[key,r["decision"]] += 1
        if selected:
            if key in accepted:
                raise ValueError(f"Duplicate accepted hold {key}. Keep both files for review.")
            accepted[key] = vector(selected)
    return accepted, attempts


def evaluate(train,root,out):
    identity, slots, x = load(train)
    if identity != ("P001","S05","normal"):
        raise ValueError("Expected P001 S05 normal training data")
    accepted, attempts = collect(root,slots)
    if not attempts:
        raise ValueError("No P002 S01 normal attempts in datasets/acquired")
    model = Hybrid().fit(x,[s[2] for s in slots.values()])
    pred = {}
    if accepted:
        pred = dict(zip(accepted,model.predict(np.stack(list(accepted.values())))))
    labels = sorted(POSES)
    totals = Counter()
    for (_,decision),count in attempts.items():
        totals[decision] += count
    print("Training P001 S05 | Evaluation P002 S01 | normal lighting")
    print("Accepted",len(pred),"/32 | retakes",totals["retake"],"| skips",totals["skipped"])
    missing = [k for k in PLAN if k not in pred]
    for k in missing:
        print("No accepted hold:",*k)
    if pred:
        y = [k[2] for k in pred]
        guesses = list(pred.values())
        correct = sum(a==b for a,b in zip(y,guesses))
        print(f"Accepted accuracy {correct}/{len(y)} = {correct/len(y):.1%}")
        if set(y)==set(labels):
            print(f"Macro F1 {f1_score(y,guesses,labels=labels,average='macro',zero_division=0):.3f}")
        print(f"Unknown {guesses.count(UNKNOWN)}/{len(y)} | included as errors")
        for hand in ("Right","Left"):
            subset = [k for k in pred if k[0]==hand]
            if subset:
                print(hand,sum(pred[k]==k[2] for k in subset),"/",len(subset))
        for k,guess in sorted(pred.items()):
            if guess!=k[2]:
                print("Mismatch:",*k,"->",guess)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"holds.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hand","round","expected","prediction","retakes","skips"])
        for k in PLAN:
            w.writerow([*k,pred.get(k,"No accepted hold"),attempts[k,"retake"],attempts[k,"skipped"]])
    with (out/"confusion.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        columns = labels + [UNKNOWN,"No accepted hold"]
        w.writerow(["Actual / predicted",*columns])
        print("Actual", *columns[:-1],"Missing")
        for pose in labels:
            c = Counter(pred.get(k,"No accepted hold") for k in PLAN if k[2]==pose)
            row = [pose,*(c[s] for s in columns)]
            w.writerow(row)
            print(*row,POSES[pose][0])
    print("Development only. Reports:",out)
    return pred


if __name__ == "__main__":
    try:
        evaluate(TRAIN,Path("datasets/acquired"),Path("outputs/cross_participant/P002_S01"))
    except (ValueError,KeyError,OSError,TypeError) as e:
        raise SystemExit(str(e))
