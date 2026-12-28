"""Whole-inscription (line-level) evaluation: v3 vs v4.

Reads every aligned estampage in a split end-to-end (no known syllable
count) and compares the predicted syllable sequence with the published
transliteration by edit distance:

  syllable accuracy = 1 - edit_distance / true_syllables

v3 = connected-component segmentation + CNN (predict.py's old path)
v4 = DP over candidate cuts + CNN + syllable LM (line_reader.py)

The test split is held out: its inscriptions were not used to train the
CNN or the LM, and DP parameters were tuned on the train split only.

Usage:
    python3 evaluate_line.py                 # test split, both readers
    python3 evaluate_line.py --split train --limit 60
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from labels import CLASSES
from common import normalize_crop
from segment import segment
from predict import load_model, classify
from line_reader import read_lines

HERE = os.path.dirname(os.path.abspath(__file__))


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nd = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            nd[j] = min(dp[j] + 1, nd[j - 1] + 1, dp[j - 1] + (x != y))
        dp = nd
    return dp[-1]


def read_v3(img, model):
    _mode, mask, lines, _med_h = segment(img)
    ink = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    pred = []
    for line in lines:
        vecs = [normalize_crop(ink.crop(
            (max(0, b["x0"] - 4), max(0, b["y0"] - 4),
             min(ink.width, b["x1"] + 5), min(ink.height, b["y1"] + 5))))
            for b in line]
        if vecs:
            pred += [CLASSES[i]["id"]
                     for i in np.argmax(classify(vecs, model), axis=1)]
    return pred


def read_v4(img, model):
    _mode, lines = read_lines(img, lambda v: classify(v, model))
    return [s["id"] for line in lines for s in line]


def score(records, reader, model):
    tot = ed = exact = count_ok = pred_tot = 0
    for rec in records:
        img = Image.open(os.path.join(HERE, "data", "real_raw", rec["image"]))
        pred = reader(img, model)
        truth = rec["syllables"]
        tot += len(truth)
        pred_tot += len(pred)
        ed += edit_distance(pred, truth)
        exact += pred == truth
        count_ok += len(pred) == len(truth)
    return {
        "inscriptions": len(records),
        "true_syllables": tot,
        "predicted_syllables": pred_tot,
        "syllable_accuracy": round(1 - ed / tot, 4) if tot else None,
        "edit_distance": ed,
        "exact_sequences": exact,
        "exact_syllable_count": f"{count_ok}/{len(records)}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    with open(os.path.join(HERE, "data", "aligned_inscriptions.json"),
              encoding="utf-8") as f:
        records = [r for r in json.load(f) if r["split"] == args.split]
    if args.limit:
        records = records[:args.limit]
    # v3 reader with the v3 CNN weights, v4 reader with v4 weights
    from cnn import load_cnn
    v3_model = ("cnn", load_cnn(os.path.join(HERE, "model_cnn.npz")))
    v4_model = load_model()
    print(f"split={args.split} inscriptions={len(records)}")
    print("v3 components:", json.dumps(score(records, read_v3, v3_model)))
    print("v4 DP line   :", json.dumps(score(records, read_v4, v4_model)))


if __name__ == "__main__":
    main()
