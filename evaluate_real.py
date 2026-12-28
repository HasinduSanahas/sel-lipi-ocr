"""Evaluate the model on held-out REAL glyph crops (data/real_test/).

These crops come from estampages whose inscriptions were not used in
training (see build_real_crops.py), so this is the honest real-data score,
unlike the synthetic validation accuracy in training_report.json.
"""
import os
from collections import Counter
import numpy as np
from PIL import Image

from labels import CLASSES
from common import normalize_crop
from predict import load_model, classify

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    root = os.path.join(HERE, "data", "real_test")
    if not os.path.isdir(root):
        print("no data/real_test yet - run collect_real.py then build_real_crops.py")
        return
    id_to_idx = {c["id"]: i for i, c in enumerate(CLASSES)}
    vecs, labels = [], []
    for cid in sorted(os.listdir(root)):
        if cid not in id_to_idx:
            continue
        for name in sorted(os.listdir(os.path.join(root, cid))):
            if name.endswith(".png"):
                vecs.append(normalize_crop(Image.open(os.path.join(root, cid, name))))
                labels.append(id_to_idx[cid])
    if not vecs:
        print("real_test is empty")
        return
    probs = classify(vecs, load_model())
    preds = np.argmax(probs, axis=1)
    labels = np.array(labels)
    acc = float((preds == labels).mean())
    top3 = float(np.mean([labels[i] in np.argsort(probs[i])[::-1][:3]
                           for i in range(len(labels))]))
    print(f"real held-out crops: {len(labels)}  classes: {len(set(labels.tolist()))}")
    print(f"top-1 accuracy: {acc*100:.1f}%   top-3 accuracy: {top3*100:.1f}%")
    conf = Counter()
    for t, p in zip(labels, preds):
        if t != p:
            conf[(CLASSES[t]["roman"], CLASSES[p]["roman"])] += 1
    print("top confusions (true -> predicted):")
    for (a, b), n in conf.most_common(12):
        print(f"  {a} -> {b}: {n}")


if __name__ == "__main__":
    main()
