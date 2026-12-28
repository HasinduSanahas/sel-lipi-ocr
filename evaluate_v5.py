"""v5 evaluation: per-script held-out numbers + router behaviour.

  python3 evaluate_v5.py --brahmi-crops    # ensemble vs v4, held-out crops
  python3 evaluate_v5.py --brahmi-lines    # whole test inscriptions, routed
  python3 evaluate_v5.py --sinhala-demo    # synthetic Serif demo line
  python3 evaluate_v5.py --photo PATH ...  # router result on given photos

Brahmi test inscriptions/crops were never trained on (v3/v4 protocol).
The Sinhala demo uses the held-out Serif family.  Photos have no ground
truth here; only confidence is reported, never an invented reading.
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from evaluate_line import edit_distance
from labels import CLASSES
from predict import read_routed, script_models

HERE = os.path.dirname(os.path.abspath(__file__))


def brahmi_crops():
    from cnn import classify_cnn, load_cnn
    from train import load_real_test
    X, y = load_real_test()
    vecs = [x.astype(np.float32) / 255 for x in X]
    out = {}
    probs = {}
    for name in ("model_cnn_v4.npz", "model_cnn.npz"):
        probs[name] = classify_cnn(vecs, load_cnn(os.path.join(HERE, name)))
    probs["ensemble_v5"] = np.mean(list(probs.values()), axis=0)
    for name, p in probs.items():
        out[name] = {
            "top1": round(float((p.argmax(1) == y).mean()), 4),
            "top3": round(float(np.mean(
                [y[i] in np.argsort(p[i])[::-1][:3]
                 for i in range(len(y))])), 4),
        }
    print("brahmi held-out crops", len(y), json.dumps(out))
    return out


def brahmi_lines(script="auto", limit=None):
    with open(os.path.join(HERE, "data", "aligned_inscriptions.json"),
              encoding="utf-8") as f:
        records = [r for r in json.load(f) if r["split"] == "test"]
        if limit:
            records = records[:limit]
    tot = ed = pred_tot = exact = count_ok = 0
    chosen = {}
    for rec in records:
        path = os.path.join(HERE, "data", "real_raw", rec["image"])
        name, _mode, lines, _scores = read_routed(path, script=script)
        chosen[name] = chosen.get(name, 0) + 1
        pred = [s["id"] for line in lines for s in line]
        truth = rec["syllables"]
        tot += len(truth); pred_tot += len(pred)
        ed += edit_distance(pred, truth)
        exact += pred == truth
        count_ok += len(pred) == len(truth)
    out = {"inscriptions": len(records), "true_syllables": tot,
           "predicted_syllables": pred_tot, "edit_distance": ed,
           "syllable_accuracy": round(1 - ed / tot, 4),
           "exact_sequences": exact,
           "exact_syllable_count": f"{count_ok}/{len(records)}",
           "router_chose": chosen}
    print(f"brahmi whole-inscription test (script={script}):",
          json.dumps(out))
    return out


def sinhala_demo():
    from make_demo_sinhala import LINES
    path = os.path.join(HERE, "demo_sinhala.png")
    name, mode, lines, scores = read_routed(path, script="auto")
    pred = [s["id"] for line in lines for s in line]
    truth = [s for line in LINES for s in line]
    ed = edit_distance(pred, truth)
    out = {"router_chose": name, "mode": mode,
           "scores": {k: round(v, 3) for k, v in scores.items()},
           "truth": truth, "predicted": pred,
           "syllable_accuracy": round(1 - ed / len(truth), 4),
           "mean_prob": round(float(np.mean(
               [s["prob"] for line in lines for s in line])), 3)}
    print("sinhala serif demo:", json.dumps(out, ensure_ascii=False))
    return out


def photo(path):
    name, mode, lines, scores = read_routed(path, script="auto")
    syl = [s for line in lines for s in line]
    out = {"photo": os.path.basename(path), "router_chose": name,
           "mode": mode, "scores": {k: round(v, 3)
                                    for k, v in scores.items()},
           "lines": len(lines), "syllables": len(syl),
           "mean_prob": round(float(np.mean([s["prob"] for s in syl])), 3)
           if syl else None,
           "confident_fraction": round(float(np.mean(
               [s["prob"] >= 0.45 for s in syl])), 3) if syl else None,
           "roman": " / ".join("".join(
               s["roman"] + ("" if s["prob"] >= 0.45 else "(?)")
               for s in line) for line in lines)}
    print(json.dumps(out, ensure_ascii=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brahmi-crops", action="store_true")
    ap.add_argument("--brahmi-lines", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sinhala-demo", action="store_true")
    ap.add_argument("--photo", nargs="*", default=[])
    args = ap.parse_args()
    if args.brahmi_crops:
        brahmi_crops()
    if args.brahmi_lines:
        brahmi_lines("auto", limit=args.limit)
    if args.sinhala_demo:
        sinhala_demo()
    for p in args.photo:
        photo(p)


if __name__ == "__main__":
    main()
