"""Prepare one development session. Run python -m scripts.build_dataset --help."""
import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.collect_guided import POSES, FEATURE_NAMES, SCHEMA

META = "participant session hand lighting round_id pose label schema trial decision acquisition_ms".split()
FIELDS = META + ["shape", "sample_ms", "thumb_x", "thumb_y", *FEATURE_NAMES]


def select(rows):
    """Choose ten distinct frames in acquisition order, including both endpoints."""
    first = rows[0]
    if any(r[k] != first[k] for r in rows for k in META):
        raise ValueError("mixed trial metadata")
    if first["decision"] in ("retake", "skipped"):
        return []
    if first["decision"] != "accepted" or first["schema"] != SCHEMA:
        raise ValueError("unexpected decision or schema")
    pose = first["pose"]
    if first["label"] != POSES[pose][0]:
        raise ValueError("incorrect pose label")
    valid = []
    total = 0
    last = -1
    for r in rows:
        if r["phase"] == "acquisition" and not total:
            continue
        t = int(r["sample_ms"])
        if r["phase"] != "sample" or not last < t < 2000:
            raise ValueError("invalid sample phase or time")
        last = t
        total += 1
        if r["status"] != "ok":
            continue
        thumb = [r["thumb_x"], r["thumb_y"]]
        values = [r[k] for k in FEATURE_NAMES]
        if thumb != ["", ""]:
            values.extend(thumb)
        if r["side"] != r["hand"] or not all(math.isfinite(float(x)) for x in values):
            raise ValueError("invalid side or features")
        shape = "Extended Thumb" if pose in ("G06", "G07") else r["label"]
        valid.append(dict(r, shape=shape))
    if len(valid) < 20 or len(valid) / total < .8:
        raise ValueError("accepted trial below collector quality minimum")
    return [valid[round(i * (len(valid)-1) / 9)] for i in range(10)]


def build(root, participant, session, hands, rounds, lighting="normal"):
    expected = {(h, str(i), p) for h in hands for i in range(1, rounds+1) for p in POSES}
    trials = {}
    seen = set()
    for path in sorted(root.glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"empty file {path}")
        r = rows[0]
        if (r["participant"], r["session"], r["lighting"]) != (participant, session, lighting) or r["hand"] not in hands:
            continue
        key = r["hand"], r["round_id"], r["pose"]
        try:
            chosen = select(rows)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if not chosen:
            continue
        if key in trials or not r["trial"] or r["trial"] in seen:
            raise ValueError(f"duplicate trial or slot {key} in {path}")
        if key not in expected:
            raise ValueError(f"unexpected slot {key} in {path}")
        seen.add(r["trial"])
        trials[key] = chosen
    missing = expected - trials.keys()
    if missing:
        raise ValueError("Missing hand/round/pose: " + ", ".join("/".join(k) for k in sorted(missing)))
    return [r for k in sorted(trials) for r in trials[k]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--participant", default="P001")
    p.add_argument("--session", default="S05")
    p.add_argument("--hands", nargs="+", choices=["Right", "Left"], default=["Right"])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--lighting", default="normal")
    a = p.parse_args()
    if a.rounds < 1:
        p.error("rounds must be positive")
    try:
        rows = build(Path("datasets/acquired"), a.participant, a.session, a.hands, a.rounds, a.lighting)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    out = Path("datasets/prepared")
    out.mkdir(parents=True, exist_ok=True)
    name = "_".join([a.participant, a.session, a.lighting, *sorted(set(a.hands)), str(a.rounds)])
    if not all(c.isalnum() or c in "_-" for c in name):
        p.error("use letters, digits, underscores and hyphens in IDs")
    target = out / (name + ".csv")
    with TemporaryDirectory(dir=out) as d:
        tmp = Path(d) / "data.csv"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        if target.exists() and target.read_bytes() != tmp.read_bytes():
            p.error(f"Different export already exists at {target}. Archive it first.")
        if not target.exists():
            tmp.replace(target)
    print(f"{len(rows)//10} trials, {len(rows)} rows, {sum(not r['thumb_y'] for r in rows)} missing thumb projections")
    print("Longest acquisition (ms):", max(int(r["acquisition_ms"]) for r in rows))
    print("Development only:", target)


if __name__ == "__main__":
    main()
