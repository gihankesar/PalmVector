"""Continuous prompted transitions. Cue times approximate display onset."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from palmvector.ml.stability import Filters, METHODS
from scripts.live_hybrid import TRAIN, POSES, Hybrid, load, measure, name, panel, predict

PLAN = tuple(POSES) + ("G01",)
STAGES = ("capture_ms", "detect_ms", "classify_ms", "display_ms")
WINDOW = "PalmVector | Continuous transitions"


def sustained(rows, method, target):
    """Onset of first observed 150 ms target run, with no gap over 200 ms."""
    first = None
    for r in rows:
        t = int(r["cue_ms"])
        if r[method] != target or int(r["gap_ms"]) > 200:
            first = None
        if r[method] == target:
            if first is None:
                first = t
            if t-first >= 150:
                return first
    return None


def summarize(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No samples")
        return
    print(rows[0]["hand"], "Cue to sustained target onset (ms), including human reaction")
    print("Target", *METHODS)
    stats = {m: [[],0,0,0,0] for m in METHODS}
    for i, target in enumerate(PLAN[1:],1):
        group = [r for r in rows if int(r["step"]) == i]
        if not group:
            continue
        times = []
        for method, s in stats.items():
            onset = sustained(group,method,target)
            times.append(onset if onset is not None else "-")
            if onset is not None:
                s[0].append(onset)
            else:
                s[1] += 1
            seq = [r[method] for r in group]
            s[2] += sum(v in POSES and v not in (PLAN[i-1],target) for v in seq)
            s[3] += sum(v in ("Unknown","Unavailable","Pending") for v in seq)
            s[4] += sum(a[method]!=b[method] for a,b in zip(group,group[1:])
                        if int(a["cue_ms"])>=1200)
        print(target,*times)
    for method,(delays,misses,other,blank,changes) in stats.items():
        print(method,"median_ms",median(delays) if delays else "-","misses",misses,
              "other_pose_frames",other,"no_label_frames",blank,"late_changes",changes)
    print("Gaps over 200 ms. Stage times in ms: previous detector, classifier, display, current capture")
    count = 0
    for a,b in zip(rows,rows[1:]):
        if int(b["gap_ms"])>200:
            count += 1
            print(a["target"],"->",b["target"],b["gap_ms"],"ms |",
                  a["detect_ms"],a["classify_ms"],a["display_ms"],b["capture_ms"])
    print("Total gaps:",count)


def run(side):
    import cv2 as cv
    from palmvector.vision.camera import Camera
    from palmvector.vision.detector import HandDetector
    _,slots,x = load(TRAIN)
    model = Hybrid().fit(x,[v[2] for v in slots.values()]).model
    filt = Filters()
    path = Path("outputs/transitions") / datetime.now().strftime(f"{side}_%Y%m%d_%H%M%S_%f.csv")
    path.parent.mkdir(parents=True,exist_ok=True)
    print("Log",path)
    data = []
    index, onset, prev = -1, None, None
    try:
        with Camera() as cam, HandDetector() as detector:
            while True:
                t0 = perf_counter()
                frame = cam.read()
                t1 = perf_counter()
                tick, image = int(frame.timestamp_ms), frame.image
                hands,_ = detector.detect(image,tick)
                t2 = perf_counter()
                row = measure(hands,side,image.shape[1],image.shape[0],tick)
                if len(hands)>1:
                    row["status"] = "ambiguous_hand"
                _,_,code,reason = predict(model,row)
                due = False
                if index >= 0:
                    elapsed = round((t1-onset)*1000)
                    outputs = filt.update(tick,side,code)
                    data.append(dict(step=index,hand=side,target=PLAN[index],cue_ms=elapsed,
                                     timestamp_ms=tick,gap_ms=0 if prev is None else tick-prev,
                                     reason=reason,**outputs))
                    prev = tick
                    due = elapsed >= 2500
                t3 = perf_counter()
                next_index = max(0,index+int(due))
                target = PLAN[min(next_index,len(PLAN)-1)]
                prompt = "Show open palm and press SPACE" if index<0 else "Follow the cue   |   Q to stop"
                view = panel(cv.flip(image,1),f"{side}   {name(target)}",
                             POSES[target][1],f"Step {min(next_index+1,len(PLAN))} / {len(PLAN)}",prompt)
                cv.imshow(WINDOW,view)
                key = cv.waitKey(1) & 255
                now = perf_counter()
                if index >= 0:
                    for k,d in zip(STAGES,(t1-t0,t2-t1,t3-t2,now-t3)):
                        data[-1][k] = round(d*1000,2)
                if key in (27,81,113) or cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1:
                    print("Stopped early. Last cue may be incomplete.")
                    break
                if due or (index<0 and key==32):
                    index += 1
                    onset = now
                    if index == len(PLAN):
                        break
    finally:
        cv.destroyAllWindows()
        if data:
            with path.open("x",newline="",encoding="utf-8") as f:
                w = csv.DictWriter(f,fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    if data:
        summarize(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hand",choices=("Right","Left"),default="Right")
    p.add_argument("--replay",type=Path)
    args = p.parse_args()
    if args.replay:
        summarize(args.replay)
    else:
        run(args.hand)
