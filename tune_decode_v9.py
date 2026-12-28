"""Tune CTC decoding on validation splits only (never held-out test).

Variants: greedy with blank-logit bias, prefix beam search, and
(Brahmi) beam + syllable bigram LM.  Prints validation syllable
accuracy for v8 and v9 models so evaluate_v9 can use the winner.
"""
import csv
import json
import os

import numpy as np
from PIL import Image

from crnn import CRNN, ctc_beam_decode, ctc_greedy_decode
from line_reader import choose_mask, get_lm, line_bands
from train_crnn_v8 import (BRAHMI_ID, LINE_H, edit_distance, line_to_array,
                           mask_line_array)
from train_handwriting_v7 import REAL_DIR, text_to_ids

HERE = os.path.dirname(os.path.abspath(__file__))


def logits_of(model, arr):
    width = max(16, (arr.shape[1] + 7) // 8 * 8)
    img = np.zeros((1, LINE_H, width), np.float32)
    img[0, :, :arr.shape[1]] = arr
    return model.forward(img).data[0, :arr.shape[1] // 8]


def brahmi_val_items(model):
    aligned = json.load(open(os.path.join(
        HERE, "data", "aligned_inscriptions.json"), encoding="utf-8"))
    train = [a for a in aligned if a["split"] == "train"]
    order = np.random.default_rng(8).permutation(len(train))
    items = []
    for i in order[:20]:
        a = train[i]
        img = Image.open(os.path.join(
            HERE, "data", "real_raw", a["image"])).convert("L")
        _mode, mask = choose_mask(img)
        bands = [logits_of(model, mask_line_array(mask, band))
                 for band in line_bands(mask)]
        items.append((bands, [BRAHMI_ID[s] for s in a["syllables"]]))
    return items


def handwriting_val_items(model):
    test = json.load(open(os.path.join(
        HERE, "real_handwriting_test.json"), encoding="utf-8"))
    test_images = {r["image"] for r in test}
    rows = [r for r in csv.DictReader(open(
        os.path.join(REAL_DIR, "data.csv"), encoding="utf-8"))
        if r["image"] not in test_images]
    order = np.random.default_rng(9).permutation(len(rows))
    items = []
    for i in order[:50]:
        r = rows[i]
        img = Image.open(os.path.join(REAL_DIR, r["image"])).convert("L")
        items.append(([logits_of(model, line_to_array(img, max_w=448))],
                      text_to_ids(r["text"])))
    return items


def score(items, model, decode):
    total_edit = total = 0
    for bands, truth in items:
        pred = []
        for logits in bands:
            ids = decode(logits, model)
            if model.class_indices:
                ids = [model.class_indices[i] for i in ids]
            pred += ids
        total_edit += edit_distance(pred, truth)
        total += len(truth)
    return 1 - total_edit / max(1, total), total_edit, total


def main():
    lm = get_lm()
    variants = {}
    for delta in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5):
        def greedy(logits, model, delta=delta):
            adj = logits.copy()
            adj[:, -1] += delta
            return ctc_greedy_decode(adj)[0]
        variants[f"greedy blank{delta:+.2f}"] = greedy
    variants["beam24"] = lambda logits, model: ctc_beam_decode(logits)[0]
    for w in (0.1, 0.3, 0.5):
        def beam_lm(logits, model, w=w):
            return ctc_beam_decode(
                logits, lm_log_prob=lm.log_prob, lm_weight=w,
                class_indices=model.class_indices)[0]
        variants[f"beam24+LM{w}"] = beam_lm

    for script, items_fn in (("brahmi", brahmi_val_items),
                             ("handwriting", handwriting_val_items)):
        for version in ("v8", "v9"):
            model = CRNN.load(os.path.join(
                HERE, f"model_crnn_{script}_{version}.npz"))
            items = items_fn(model)
            print(f"== {script} {version} (validation) ==", flush=True)
            for name, decode in variants.items():
                if script == "handwriting" and "LM" in name:
                    continue  # Brahmi syllable LM does not apply
                acc, edit, total = score(items, model, decode)
                print(f"  {name:18s} acc {acc:.4f} edit {edit}/{total}",
                      flush=True)


if __name__ == "__main__":
    main()
