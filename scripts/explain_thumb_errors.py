"""Explain hybrid shape errors using exact pairwise logistic score differences."""
import csv
from pathlib import Path

import numpy as np

from palmvector.ml.thumb_hybrid import Hybrid, shape
from scripts.evaluate_baseline import FEATURE_NAMES, ROOT, load


def contributions(model, row, actual, predicted):
    """Positive terms favor the predicted shape over the intended shape."""
    scaler, clf = model.steps[0][1], model.steps[1][1]
    labels = list(clf.classes_)
    i, j = labels.index(actual), labels.index(predicted)
    z = scaler.transform(row[None, :31])[0]
    terms = dict(zip(FEATURE_NAMES, z * (clf.coef_[j] - clf.coef_[i])))
    terms["intercept"] = clf.intercept_[j] - clf.intercept_[i]
    scores = model.decision_function(row[None, :31])[0]
    if not np.isclose(sum(terms.values()), scores[j] - scores[i]):
        raise ValueError("Score decomposition failed")
    return terms


def explain(train, dev, output):
    a, train_slots, x = load(train)
    b, slots, z = load(dev)
    if a[0] == b[0] or train_slots.keys() & slots.keys():
        raise ValueError("Expected separate participants and trials")
    hybrid = Hybrid().fit(x, [v[2] for v in train_slots.values()])
    print("Training", a, "Evaluation", b)
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["hand","round","actual","prediction","shape","margin",
                         "thumb_sum","remaining_sum","intercept",*FEATURE_NAMES])
        for slot, row, pred, guessed in zip(slots.values(), z, hybrid.predict(z),
                                           hybrid.model.predict(z[:, :31])):
            hand, rep, code = slot
            if pred == code:
                continue
            errors += 1
            print(hand, rep, code, "->", pred)
            if shape(code) == guessed:
                print("  Shape matched. Check screen orientation or missing projection.")
                writer.writerow([*slot,pred,guessed]+[""]*(4+len(FEATURE_NAMES)))
                continue
            terms = contributions(hybrid.model, row, shape(code), guessed)
            bias = terms.pop("intercept")
            thumb = sum(v for k,v in terms.items() if k.startswith("thumb_"))
            rest = sum(terms.values()) - thumb
            margin = thumb + rest + bias
            print(f"  margin={margin:+.3f} thumb={thumb:+.3f} other={rest:+.3f} bias={bias:+.3f}")
            top = sorted(terms,key=lambda k: abs(terms[k]),reverse=True)[:3]
            print(" ", " ".join(f"{k}={terms[k]:+.3f}" for k in top))
            writer.writerow([*slot,pred,guessed,margin,thumb,rest,bias,*terms.values()])
    print(f"{errors} errors across {len(slots)} accepted holds. Saved {output}")
    return errors


if __name__ == "__main__":
    explain(ROOT/"P001_S05_normal_Left_Right_2.csv",ROOT/"P003_S01_normal_Left_Right_2.csv",
            Path("outputs/cross_participant/P003_S01/shape_errors.csv"))
