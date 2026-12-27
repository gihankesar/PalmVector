"""Synthetic rotation of trial-median screen directions, holding anatomy fixed."""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.evaluate_baseline import ROOT, load

UP, DOWN = "G06", "G07"
ANGLES = np.arange(0, 361, 5)


def rotate(row, degrees):
    # Screen +y points down, so positive angles turn clockwise.
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    x, y = row[-2:]
    out = np.tile(row.astype(float), (len(a), 1))
    out[:, -2] = c*x - s*y
    out[:, -1] = s*x + c*y
    return out


def sweep(train, dev):
    a, ts, x = load(train)
    b, ds, z = load(dev)
    if a[:2] == b[:2] or ts.keys() & ds.keys():
        raise ValueError("Overlapping sessions or trials")
    if not np.isfinite(x).all():
        raise ValueError("Missing training projection")
    labels = [v[2] for v in ts.values()]
    records = []
    for n in (31, 33):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(x[:, :n], labels)
        for (trial, (hand, rep, pose)), row in zip(ds.items(), z):
            if pose not in (UP, DOWN):
                continue
            if not np.isfinite(row).all() or np.linalg.norm(row[-2:]) < 1e-8:
                raise ValueError(f"Undefined direction in {trial}")
            # Probe both horizontal directions exactly, retaining original magnitude.
            start = np.degrees(np.arctan2(row[-1], row[-2]))
            degrees = np.r_[ANGLES, (-start) % 360, (180-start) % 360]
            probes = ["sweep"] * len(ANGLES) + ["right", "left"]
            points = rotate(row, degrees)
            probs = model.predict_proba(points[:, :n])
            for angle, probe, point, p in zip(degrees, probes, points, probs):
                scores = dict(zip(model.classes_, p))
                records.append(dict(dim=n, trial=trial, hand=hand, round_id=rep,
                    source=pose, probe=probe, clockwise_deg=angle,
                    thumb_x=point[-2], thumb_y=point[-1], winner=model.classes_[p.argmax()],
                    **{"p_"+k: v for k, v in scores.items()}))
    return records


def report(rows, out):
    from matplotlib.figure import Figure
    out.mkdir(parents=True, exist_ok=True)
    with (out/"thumb_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(12, 8))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(top=.81, bottom=.15, hspace=.32, wspace=.11)
    fig.suptitle("How does thumb direction change the prediction?", fontsize=19, y=.97)
    for j, n in enumerate((31, 33)):
        data = [r for r in rows if r["dim"] == n]
        for angle in (0, 180):
            group = [r for r in data if r["probe"] == "sweep" and r["clockwise_deg"] == angle]
            hits = sum(r["winner"] == (r["source"] if angle == 0 else
                       {UP: DOWN, DOWN: UP}[r["source"]]) for r in group)
            print(f"{n}D {angle} deg: {hits}/{len(group)} correct")
        for side in ("right", "left"):
            group = [r for r in data if r["probe"] == side]
            u, d = [sum(r["winner"] == code for r in group) for code in (UP, DOWN)]
            gap = np.mean([abs(r["p_G06"]-r["p_G07"]) for r in group])
            print(f"{n}D horizontal {side}: up={u} down={d} other={len(group)-u-d} mean absolute probability gap={gap:.3f}")
        for i, pose in enumerate((UP, DOWN)):
            ax = axes[i, j]
            group = [r for r in data if r["source"] == pose and r["probe"] == "sweep"]
            for code, color, label in [(UP,"#00766c","Thumbs up"),(DOWN,"#c34c16","Thumbs down"),
                                       (None,"#64748b","Other six combined")]:
                values = [r["p_"+code] if code else 1-r["p_G06"]-r["p_G07"] for r in group]
                curves = np.asarray(values).reshape(-1, len(ANGLES))
                ax.fill_between(ANGLES, curves.min(0), curves.max(0), color=color, alpha=.11)
                ax.plot(ANGLES, curves.mean(0), color=color, lw=2.4, label=label)
            ax.set(title=f"{n}D   /   Starts thumbs {'up' if i==0 else 'down'}",
                   xticks=ANGLES[::9], xlim=(0,360), ylim=(-.015,1.015))
            ax.grid(alpha=.2)
            if not j:
                ax.set_ylabel("Model probability")
            if i:
                ax.set_xlabel("Clockwise turn from recorded pose (degrees)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.92), ncol=3, frameon=False)
    fig.text(.5,.035,"Synthetic feature rotation   /   S05 training, S06 validation   /   Lines show means and shading shows ranges across four holds per panel.",ha="center")
    for ext in ("png","pdf"):
        fig.savefig(out/("thumb_sweep."+ext), dpi=180)
    print("Saved CSV, PNG and PDF in", out)


if __name__ == "__main__":
    paths = [ROOT/f"P001_{s}_normal_Left_Right_2.csv" for s in ("S05","S06")]
    report(sweep(*paths), Path("outputs/thumb_sweep"))
