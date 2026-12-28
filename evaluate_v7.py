"""Evaluate v7: demos (regression), held-out real handwriting lines
(v7 vs v6 model, same masks/reader), and Hasindu's three real
handwriting photos (held out, never trained on).

Writes training_report_v7.json.  Real held-out lines come from
real_handwriting_test.json (written by train_handwriting_v7.py; the
123 lines of HF sarmisarmitha/sinhala-handwritten-ocr-623 not trained
on).  A 16-line evenly spaced sample is read with both models.
"""
import json
import os

import numpy as np
from PIL import Image

from labels_handwriting import HANDWRITING_CLASSES
from predict import HANDWRITING_PARAMS, read_routed
from segment import candidate_masks
from train_handwriting_v7 import REAL_DIR, text_to_ids

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = {
    "sticky": "/home/hatch/workspace/user/media_library/image/23/"
              "23dbaf6ea95d150bdc8cae902c9e85339ae8c8ef8af5d1a5475c196bbf32d60a.jpg",
    "maths_note": "/home/hatch/workspace/user/media_library/image/0a/"
                  "0ab55fb1e8c7630f075a4b4936416cb182f7c2b5ce4989e61b3cb38f4851879e.jpg",
    "whiteboard": "/home/hatch/workspace/user/media_library/image/e1/"
                  "e1a61ad1a2d6973189b50519ef66bc953d3b98144579de69bbae6b17462dc2f4.jpg",
}


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y))
            prev = cur
    return dp[-1]


def summarise(lines):
    syl = [s for line in lines for s in line]
    return {
        "n_lines": len(lines),
        "lines": ["".join(s["sinhala"] + ("" if s["prob"] >= 0.45
                                          else "(?)") for s in line)
                  for line in lines],
        "predicted_ids": [s["id"] for s in syl],
        "mean_prob": round(float(np.mean([s["prob"] for s in syl])), 3)
        if syl else 0.0,
        "confident_frac": round(float(np.mean(
            [s["prob"] >= 0.45 for s in syl])), 3) if syl else 0.0,
    }


def read_with_model(path, model_file, classes):
    """Best-confidence reading over dark/light mask variants with one
    handwriting model (same procedure for v6 and v7 comparison)."""
    from cnn import classify_cnn, load_cnn
    from line_reader import line_bands, read_mask_lines, reading_score
    weights = load_cnn(os.path.join(HERE, model_file))
    fn = lambda vecs: classify_cnn(vecs, weights)  # noqa: E731
    img = Image.open(path).convert("L")
    best = None
    for mode, mask in candidate_masks(img):
        if mode not in ("dark-on-light", "dark-adaptive"):
            continue
        bands = line_bands(mask)
        if not bands:
            continue
        lines = read_mask_lines(mask, fn, HANDWRITING_PARAMS,
                                classes=classes, bands=bands)
        score = reading_score(lines)
        if best is None or score > best[0]:
            best = (score, mode, lines)
    if best is None:
        return "none", []
    return best[1], best[2]


def main():
    report = {}

    # --- demos / regression through the full router ---
    demos = [
        ("handwriting_demo", "demo_handwriting.png", "handwriting",
         ["ke", "tu", "va", "ka", "pa", "ri", "maa", "va", "sym_arrow",
          "digit_1", "sym_slash", "digit_3", "sym_pi", "lat_r",
          "sym_sup2", "lat_h", "si", "li", "nhal", "dda", "ra", "ya",
          "pa", "ri", "maa", "va", "sym_arrow", "sym_pi", "lat_r",
          "sym_sup2", "lat_h"]),
        ("sinhala_demo_auto", "demo_sinhala.png", "auto",
         ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra",
          "ja", "bu", "dha", "sa", "ra", "nna", "le", "nne"]),
        ("brahmi_demo_auto", "demo_inscription.png", "auto",
         ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra",
          "ja", "bu", "dha", "sa", "ra", "nna"]),
    ]
    for name, path, script, truth in demos:
        chosen, mode, lines, scores = read_routed(
            os.path.join(HERE, path), script=script)
        entry = summarise(lines)
        entry.update({"script_chosen": chosen, "mode": mode,
                      "scores": {k: round(v, 3) for k, v in scores.items()},
                      "truth_ids": truth})
        dist = edit_distance(entry["predicted_ids"], truth)
        entry["edit_distance"] = dist
        entry["syllable_accuracy"] = round(1 - dist / len(truth), 4)
        report[name] = entry
        print(name, chosen, mode, entry["lines"],
              "acc", entry["syllable_accuracy"], flush=True)

    # --- synthetic held-out crops: v7 vs v6 on the SAME v7 test set
    # (v6 scored only on the classes it has; v7 augmentation is harder
    # than v6's, so v6's published 45.9% is not directly comparable) ---
    from cnn import classify_cnn, load_cnn
    from train_handwriting import SINHALA_TEST_FONTS, SYMBOL_TEST_FONTS
    from train_handwriting_v7 import make_synthetic
    X, y = make_synthetic(888, SINHALA_TEST_FONTS, SYMBOL_TEST_FONTS, 2, 6)
    for tag, model_file in [("v7", "model_handwriting.npz"),
                            ("v6", "model_handwriting_v6.npz")]:
        weights = load_cnn(os.path.join(HERE, model_file))
        probs = np.concatenate([
            classify_cnn([row / 255.0 for row in X[s:s + 512]], weights)
            for s in range(0, len(X), 512)])
        mask = y < probs.shape[1]
        top1 = float((np.argmax(probs[mask], 1) == y[mask]).mean())
        top3 = float(np.mean([y[mask][i] in
                              np.argsort(probs[mask][i])[::-1][:3]
                              for i in range(mask.sum())]))
        report[f"synthetic_heldout_{tag}"] = {
            "images_scored": int(mask.sum()), "top1": round(top1, 4),
            "top3": round(top3, 4)}
        print(f"synthetic held-out {tag}: top1 {top1:.3f} top3 {top3:.3f} "
              f"on {int(mask.sum())} crops", flush=True)

    # --- held-out real handwriting lines: v7 vs v6 ---
    with open(os.path.join(HERE, "real_handwriting_test.json"),
              encoding="utf-8") as f:
        test_rows = json.load(f)
    sample = test_rows[::max(1, len(test_rows) // 16)][:16]
    for tag, model_file, classes in [
            ("v7", "model_handwriting.npz", HANDWRITING_CLASSES),
            ("v6", "model_handwriting_v6.npz", HANDWRITING_CLASSES[:493])]:
        total_edit = total_truth = exact = 0
        examples = []
        for row in sample:
            path = os.path.join(REAL_DIR, row["image"])
            _mode, lines = read_with_model(path, model_file, classes)
            pred = [s["id"] for line in lines for s in line]
            truth = [HANDWRITING_CLASSES[i]["id"]
                     for i in text_to_ids(row["text"])]
            dist = edit_distance(pred, truth)
            total_edit += dist
            total_truth += len(truth)
            exact += int(dist == 0)
            if len(examples) < 5:
                examples.append({
                    "truth": row["text"],
                    "read": summarise(lines)["lines"],
                })
        acc = 1 - total_edit / max(1, total_truth)
        report[f"real_heldout_lines_{tag}"] = {
            "lines_read": len(sample),
            "truth_syllables": total_truth,
            "edit_distance": total_edit,
            "syllable_accuracy": round(acc, 4),
            "exact_lines": exact,
            "examples": examples,
        }
        print(f"real held-out lines {tag}: acc {acc:.3f} "
              f"edit {total_edit}/{total_truth} exact {exact}/"
              f"{len(sample)}", flush=True)

    # --- Hasindu's three photos (held out) through the full router ---
    for name, path in PHOTOS.items():
        if not os.path.exists(path):
            report[name] = {"missing": path}
            continue
        chosen, mode, lines, scores = read_routed(path,
                                                  script="handwriting")
        entry = summarise(lines)
        entry.update({"script_chosen": chosen, "mode": mode,
                      "scores": {k: round(v, 3) for k, v in scores.items()}})
        report[name] = entry
        print(name, chosen, mode, entry["lines"],
              "mean_prob", entry["mean_prob"], flush=True)

    with open(os.path.join(HERE, "training_report_v7.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote training_report_v7.json")


if __name__ == "__main__":
    main()
