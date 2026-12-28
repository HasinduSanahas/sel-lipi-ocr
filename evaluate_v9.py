"""Evaluate v9 CRNN+CTC vs v8/v7 on the same held-out sets.

* Brahmi: 47 held-out inscriptions / 751 syllables, whole-inscription
  (v7 DP reader: 38.2%; v8 CTC: 23.2%).  Same mask choice (choose_mask) + line bands.
* Inscription 1093 (held out, true "Bata-Soṇaha leṇe").
* Handwriting: same 16-line evenly spaced sample of the 123 held-out
  real lines as evaluate_v7.py (v7: -35.5%; v8 CTC: +16.3%).
* Demos through predict.py router (regression) + CTC reader directly.
* Hasindu's real photos (never trained on): stone inscription,
  Tamil/Grantha-like inscription, maths sticky note, maths note,
  whiteboard.

Writes training_report_v9.json.
"""
import json
import os

import numpy as np
from PIL import Image

from crnn_reader import load_crnn, read_array, read_crnn
from labels import CLASSES as BRAHMI_CLASSES
from labels_handwriting import HANDWRITING_CLASSES
from line_reader import choose_mask, line_bands
from train_crnn_v8 import (BRAHMI_ID, edit_distance, line_to_array,
                           mask_line_array)
from train_handwriting_v7 import REAL_DIR, text_to_ids

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = {
    "stone_inscription": (
        "/home/hatch/workspace/user/media_library/image/image-f92ede93.png",
        "brahmi"),
    "tamil_grantha_inscription": (
        "/home/hatch/workspace/user/media_library/image/fe/"
        "fe5e65f45b6849b395339a7bef106c5fc667088604d69b8a3532a5ba5c088cee.jpg",
        "brahmi"),
    "sticky": ("/home/hatch/workspace/user/media_library/image/23/"
               "23dbaf6ea95d150bdc8cae902c9e85339ae8c8ef8af5d1a5475c196bbf32d60a.jpg",
               "handwriting"),
    "maths_note": ("/home/hatch/workspace/user/media_library/image/0a/"
                   "0ab55fb1e8c7630f075a4b4936416cb182f7c2b5ce4989e61b3cb38f4851879e.jpg",
                   "handwriting"),
    "whiteboard": ("/home/hatch/workspace/user/media_library/image/e1/"
                   "e1a61ad1a2d6973189b50519ef66bc953d3b98144579de69bbae6b17462dc2f4.jpg",
                   "handwriting"),
}


def summarise(lines):
    syl = [s for line in lines for s in line]
    return {
        "n_lines": len(lines),
        "lines": ["".join(s["sinhala"] + ("" if s["prob"] >= 0.45
                                          else "(?)") for s in line)
                  for line in lines],
        "roman_lines": ["-".join(s["roman"] for s in line) for line in lines],
        "predicted_ids": [s["id"] for s in syl],
        "mean_prob": round(float(np.mean([s["prob"] for s in syl])), 3)
        if syl else 0.0,
        "confident_frac": round(float(np.mean(
            [s["prob"] >= 0.45 for s in syl])), 3) if syl else 0.0,
    }


def main():
    report = {}

    # --- Brahmi held-out 47 whole inscriptions ---
    model = load_crnn("brahmi")
    aligned = json.load(open(os.path.join(
        HERE, "data", "aligned_inscriptions.json"), encoding="utf-8"))
    test = [a for a in aligned if a["split"] == "test"]
    total_edit = total = exact_count = exact_seq = 0
    per_inscription = []
    for a in test:
        path = os.path.join(HERE, "data", "real_raw", a["image"])
        img = Image.open(path).convert("L")
        _mode, mask = choose_mask(img)
        pred = []
        for band in line_bands(mask):
            ids, _c, _ = read_array(model, mask_line_array(mask, band))
            pred += ids
        truth = [BRAHMI_ID[s] for s in a["syllables"]]
        dist = edit_distance(pred, truth)
        total_edit += dist
        total += len(truth)
        exact_count += int(len(pred) == len(truth))
        exact_seq += int(dist == 0)
        per_inscription.append({
            "number": a["number"],
            "truth": a["transliteration"],
            "read_roman": "-".join(BRAHMI_CLASSES[i]["roman"] for i in pred),
            "edit": dist, "truth_syllables": len(truth),
            "pred_syllables": len(pred)})
    acc = 1 - total_edit / total
    report["brahmi_heldout_47"] = {
        "syllable_accuracy": round(acc, 4),
        "edit_distance": total_edit, "truth_syllables": total,
        "exact_count": exact_count, "exact_sequence": exact_seq,
        "v7_dp_accuracy": 0.382, "v8_ctc_accuracy": 0.2317,
        "per_inscription": per_inscription}
    print(f"brahmi held-out 47: acc {acc:.3f} edit {total_edit}/{total} "
          f"count exact {exact_count}/47 seq exact {exact_seq}/47 "
          f"(v7 DP 0.382, v8 CTC 0.232)", flush=True)
    for entry in per_inscription:
        if entry["number"] == "1093":
            report["inscription_1093"] = entry
            print("1093 truth:", entry["truth"],
                  "| v9 read:", entry["read_roman"], flush=True)

    # --- handwriting held-out 16-line sample (same as v7) ---
    hw_model = load_crnn("handwriting")
    test_rows = json.load(open(os.path.join(
        HERE, "real_handwriting_test.json"), encoding="utf-8"))
    sample = test_rows[::max(1, len(test_rows) // 16)][:16]
    total_edit = total = exact = 0
    examples = []
    for row in sample:
        img = Image.open(os.path.join(REAL_DIR, row["image"])).convert("L")
        ids, _c, _ = read_array(hw_model, line_to_array(img, max_w=448))
        truth = text_to_ids(row["text"])
        dist = edit_distance(ids, truth)
        total_edit += dist
        total += len(truth)
        exact += int(dist == 0)
        if len(examples) < 5:
            examples.append({
                "truth": row["text"],
                "read": "".join(HANDWRITING_CLASSES[i]["sinhala"]
                                for i in ids)})
    acc = 1 - total_edit / max(1, total)
    report["handwriting_heldout_16"] = {
        "syllable_accuracy": round(acc, 4),
        "edit_distance": total_edit, "truth_syllables": total,
        "exact_lines": exact, "v7_accuracy": -0.355, "v8_ctc_accuracy": 0.1634,
        "examples": examples}
    print(f"handwriting held-out 16: acc {acc:.3f} "
          f"edit {total_edit}/{total} exact {exact}/16 (v7 -0.355, v8 +0.163)",
          flush=True)

    # --- handwriting: full 123 held-out lines, ensemble vs singles ---
    from crnn import CRNN
    full = {}
    for name, model in (("v8_single", CRNN.load(os.path.join(
                            HERE, "model_crnn_handwriting_v8.npz"))),
                        ("v9_single", CRNN.load(os.path.join(
                            HERE, "model_crnn_handwriting_v9.npz"))),
                        ("v9_ensemble", hw_model)):
        total_edit = total = 0
        for row in test_rows:
            img = Image.open(os.path.join(
                REAL_DIR, row["image"])).convert("L")
            ids, _c, _ = read_array(model, line_to_array(img, max_w=448))
            truth = text_to_ids(row["text"])
            total_edit += edit_distance(ids, truth)
            total += len(truth)
        full[name] = {"syllable_accuracy": round(1 - total_edit / total, 4),
                      "edit_distance": total_edit, "truth_syllables": total}
        print("handwriting full 123", name, full[name], flush=True)
    report["handwriting_heldout_123"] = full

    # --- demos: CTC directly + router regression ---
    from predict import read_routed
    demos = [
        ("brahmi_demo_ctc", "demo_inscription.png", "brahmi",
         ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra",
          "ja", "bu", "dha", "sa", "ra", "nna"]),
        ("handwriting_demo_ctc", "demo_handwriting.png", "handwriting",
         ["ke", "tu", "va", "ka", "pa", "ri", "maa", "va", "sym_arrow",
          "digit_1", "sym_slash", "digit_3", "sym_pi", "lat_r",
          "sym_sup2", "lat_h", "si", "li", "nhal", "dda", "ra", "ya",
          "pa", "ri", "maa", "va", "sym_arrow", "sym_pi", "lat_r",
          "sym_sup2", "lat_h"]),
    ]
    for name, path, script, truth in demos:
        mode, lines = read_crnn(os.path.join(HERE, path), script)
        entry = summarise(lines)
        dist = edit_distance(entry["predicted_ids"], truth)
        entry.update({"mode": mode, "edit_distance": dist,
                      "syllable_accuracy": round(1 - dist / len(truth), 4)})
        report[name] = entry
        print(name, mode, entry["lines"], "acc",
              entry["syllable_accuracy"], flush=True)
    for name, path, script, truth in [
            ("sinhala_demo_auto", "demo_sinhala.png", "auto",
             ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra",
              "ja", "bu", "dha", "sa", "ra", "nna", "le", "nne"]),
            ("brahmi_demo_auto", "demo_inscription.png", "auto",
             ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra",
              "ja", "bu", "dha", "sa", "ra", "nna"])]:
        chosen, mode, lines, scores = read_routed(
            os.path.join(HERE, path), script=script)
        entry = summarise(lines)
        dist = edit_distance(entry["predicted_ids"], truth)
        entry.update({"script_chosen": chosen, "mode": mode,
                      "edit_distance": dist,
                      "syllable_accuracy": round(1 - dist / len(truth), 4)})
        report[name] = entry
        print(name, chosen, mode, entry["lines"], "acc",
              entry["syllable_accuracy"], flush=True)

    # --- Hasindu's real photos ---
    for name, (path, script) in PHOTOS.items():
        if not os.path.exists(path):
            report[name] = {"missing": path}
            print(name, "MISSING", path, flush=True)
            continue
        mode, lines = read_crnn(path, script)
        entry = summarise(lines)
        entry.update({"mode": mode, "script": script})
        report[name] = entry
        print(name, mode, entry["lines"], "mean_prob",
              entry["mean_prob"], flush=True)

    with open(os.path.join(HERE, "training_report_v9.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote training_report_v9.json")


if __name__ == "__main__":
    main()
