"""Compare one accepted trial per gesture. Within-session descriptions only."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from palmvector.geometry.anatomical import FEATURE_NAMES, SCHEMA
from scripts.collect_guided import POSES

NAMES = (*FEATURE_NAMES, "thumb_x", "thumb_y")


def load_trials(folder, target):
    trials = {}
    excluded = waiting = 0
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        r = rows[0]
        if tuple(r[k] for k in ("participant", "session", "hand", "lighting")) != target:
            continue
        if r["decision"] != "accepted":
            excluded += 1
            continue
        pose = r["pose"]
        if pose in trials:
            raise ValueError(f"Multiple accepted {pose} trials. Select one round before comparing.")
        if pose not in POSES or r["schema"] != SCHEMA or r["label"] != POSES[pose][0]:
            raise ValueError(f"Unexpected pose, label or schema: {path}")
        waiting += sum(row["phase"] == "acquisition" for row in rows)
        valid = []
        for row in rows:
            if row["phase"] != "sample" or row["status"] != "ok":
                continue
            if any(row[k] != r[k] for k in ("trial","pose","decision","schema","hand")) or row["side"] != target[2]:
                raise ValueError(f"Inconsistent trial metadata: {path}")
            values = np.array([float(row[n]) if row[n] else np.nan for n in NAMES])
            if not np.isfinite(values[:31]).all():
                raise ValueError(f"Invalid anatomical feature: {path}")
            valid.append(values)
        if len(valid) < 2:
            raise ValueError(f"Too few usable rows in {path}")
        trials[pose] = np.stack(valid)
    missing = set(POSES) - trials.keys()
    if missing:
        raise ValueError(f"Missing accepted trials: {sorted(missing)}")
    print(f"{len(trials)} accepted trials, {sum(map(len,trials.values()))} usable frames, "
          f"{excluded} excluded trials, {waiting} acquisition rows in accepted trials")
    return trials


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(trials, out):
    out.mkdir(parents=True, exist_ok=True)
    summary, pairs, bounds = [], [], {}
    for code in sorted(trials):
        data = trials[code]
        bounds[code] = np.percentile(data[:,:31], [5,95], axis=0)
        for name, column in zip(NAMES, data.T):
            x = column[np.isfinite(column)]
            q = np.percentile(x,[5,50,95]) if x.size else (None,)*3
            summary.append(dict(pose=code,feature=name,n=len(x),p05=q[0],median=q[1],p95=q[2]))
        if code in ("G06","G07"):
            y = data[:,-1]
            y = y[np.isfinite(y)]
            sign = -1 if code == "G06" else 1
            print(f"{code} thumb Y: expected sign {sum(sign*y>0)}/{len(y)}, "
                  f"missing={len(data)-len(y)}, median={np.median(y) if y.size else 'NA'}")
    for a,b in combinations(sorted(trials),2):
        low,high = bounds[a]
        lo,hi = bounds[b]
        mask = (high < lo) | (hi < low)
        names = [name for name,yes in zip(FEATURE_NAMES,mask) if yes]
        pairs.append(dict(first=a,second=b,disjoint_31=len(names),features="|".join(names)))
    pairs.sort(key=lambda r:r["disjoint_31"])
    print("Pair: number of anatomical features with disjoint 5th-95th percentile ranges")
    for row in pairs:
        print(f"{row['first']} vs {row['second']}: {row['disjoint_31']}/31")
    write(out/"pairs.csv",pairs)
    write(out/"features.csv",summary)
    print("Descriptive only. No accuracy estimate. Saved to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant",default="P001")
    parser.add_argument("--session",default="S04")
    parser.add_argument("--hand",choices=["Left","Right"],default="Right")
    parser.add_argument("--lighting",default="normal")
    args = parser.parse_args()
    target = (args.participant,args.session,args.hand,args.lighting)
    analyze(load_trials(Path("datasets/acquired"),target),
            Path("outputs") / ("pilot_"+"_".join(target)))
