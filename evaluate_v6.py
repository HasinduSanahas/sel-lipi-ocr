"""v6 evaluation: handwriting demo, demo regressions, sticky-note test.

  python3 evaluate_v6.py                 # all of the below
  python3 evaluate_v6.py --sticky PATH   # handwriting read of a photo

The sticky-note photo is a held-out real test (never trained on); its
output is reported with confidence, never presented as a correct
reading unless the syllables actually match the known formulas.
"""
import argparse
import json
import os

from evaluate_line import edit_distance
from predict import read_routed

HERE = os.path.dirname(os.path.abspath(__file__))


def summarise(name, path, script, truth=None):
    chosen, mode, lines, scores = read_routed(path, script=script)
    pred = [s["id"] for line in lines for s in line]
    text = ["".join(s["sinhala"] + ("" if s["prob"] >= 0.45 else "(?)")
                    for s in line) for line in lines]
    out = {"test": name, "script_requested": script, "script_chosen": chosen,
           "mode": mode, "scores": {k: round(v, 3) for k, v in scores.items()},
           "predicted_ids": pred, "lines": text,
           "mean_prob": round(float(sum(s["prob"] for line in lines
                                        for s in line) / max(1, len(pred))), 3)}
    if truth is not None:
        ed = edit_distance(pred, truth)
        out.update({"truth_ids": truth, "edit_distance": ed,
                    "syllable_accuracy": round(1 - ed / len(truth), 4),
                    "exact": pred == truth})
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sticky", default=None)
    args = ap.parse_args()
    results = {}
    from make_demo_handwriting import make, truth_ids
    demo = make()
    results["handwriting_demo"] = summarise(
        "synthetic handwritten demo (unseen Serif/Liberation)", demo,
        "handwriting", truth_ids())
    from make_demo_sinhala import LINES as SIN_LINES
    truth = [t for line in SIN_LINES for t in line]  # already class ids
    results["sinhala_demo_auto"] = summarise(
        "later-Sinhala demo regression (auto)",
        os.path.join(HERE, "demo_sinhala.png"), "auto", truth)
    brahmi_truth = ["de", "va", "na", "pi", "ya", "ti", "sa", "ma",
                    "ha", "ra", "ja", "bu", "dha", "sa", "ga", "nna"]
    results["brahmi_demo_auto"] = summarise(
        "Brahmi demo regression (auto)",
        os.path.join(HERE, "demo_inscription.png"), "auto", brahmi_truth)
    if args.sticky:
        results["sticky_handwriting"] = summarise(
            "sticky note (held-out real handwriting)", args.sticky,
            "handwriting")
        results["sticky_auto"] = summarise(
            "sticky note (auto router)", args.sticky, "auto")
    with open(os.path.join(HERE, "training_report_v6.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
