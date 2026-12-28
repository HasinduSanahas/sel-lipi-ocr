"""Fine-tune the v3 CNN for v4 whole-line reading.

The DP line reader (line_reader.py) classifies candidate cells whose
cuts are imperfect: a cell may contain a slice of the neighbouring
glyph, or be missing a slice of its own glyph where the cut passed
through a touching stroke.  The v3 CNN only ever saw clean, tightly
cropped glyphs, so v4 fine-tunes it (from the v3 weights, low LR) on
the same synthetic + real mix PLUS cut-robustness augmentation of real
crops:

  * neighbour fragment: a vertical slice of another real glyph pasted
    at the left/right edge of the cell
  * cut-through: 5-22% trimmed off the left or right of the glyph
  * both, with mild geometry/contrast variation

Held-out real crops (data/real_test/) are evaluated every epoch and
never trained on.  Weights go to model_cnn_v4.npz; predict.py prefers
them over model_cnn.npz (v3) when present.
"""
import json
import os
import time
from collections import defaultdict

import numpy as np
from PIL import Image

from labels import CLASSES
from common import normalize_crop, augment_real
from train import make_dataset, load_real, load_real_test, softmax, _real_items
from train_cnn import CNN, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 5
BATCH = 256
LR = 0.0007


def augment_cut(img, donor, rng):
    """Simulate an imperfect DP cell around one real glyph crop."""
    img = img.convert("L")
    mode = rng.random()
    if mode < 0.55 and donor is not None:
        # neighbour fragment at one edge
        donor = donor.convert("L").resize(
            (max(8, int(img.width * rng.uniform(0.7, 1.1))),
             max(8, int(img.height * rng.uniform(0.85, 1.1)))),
            Image.BILINEAR)
        frag_w = max(3, int(donor.width * rng.uniform(0.10, 0.38)))
        canvas = Image.new("L", (img.width + frag_w, img.height), 255)
        if rng.random() < 0.5:  # fragment on the left
            canvas.paste(donor.crop((donor.width - frag_w, 0,
                                     donor.width, donor.height)), (0, 0))
            canvas.paste(img, (frag_w, 0))
        else:                   # fragment on the right
            canvas.paste(img, (0, 0))
            canvas.paste(donor.crop((0, 0, frag_w, donor.height)),
                         (img.width, 0))
        img = canvas
    if mode >= 0.35:
        # cut through the glyph itself
        trim = int(img.width * rng.uniform(0.05, 0.22))
        if trim > 0:
            if rng.random() < 0.5:
                img = img.crop((trim, 0, img.width, img.height))
            else:
                img = img.crop((0, 0, img.width - trim, img.height))
    return augment_real(img, rng)


def make_cut_dataset(n_per_class=90, seed=2024):
    """Class-balanced cut-augmented variants of the real train crops."""
    items = _real_items("real")
    by_class = defaultdict(list)
    for path, y in items:
        by_class[y].append(path)
    all_paths = [p for p, _ in items]
    rng = np.random.default_rng(seed)
    cache = {}

    def load(path):
        if path not in cache:
            cache[path] = Image.open(path).convert("L")
        return cache[path]

    vecs, labels = [], []
    for y, paths in sorted(by_class.items()):
        for _ in range(n_per_class):
            img = load(paths[rng.integers(len(paths))])
            donor = load(all_paths[rng.integers(len(all_paths))])
            vec = normalize_crop(augment_cut(img, donor, rng))
            vecs.append((vec * 255).astype(np.uint8))
            labels.append(y)
    return np.stack(vecs), np.array(labels, dtype=np.int64), len(by_class)


def main():
    t0 = time.time()
    print("generating synthetic + real + cut-augmented data...", flush=True)
    Xsyn, ysyn = make_dataset(20, seed=1234)
    Xreal, yreal, n_real_crops, n_real_classes = load_real(target_per_class=80)
    Xcut, ycut, _ = make_cut_dataset()
    Xtr = np.concatenate([Xsyn, Xreal, Xcut])
    ytr = np.concatenate([ysyn, yreal, ycut])
    Xtest, ytest = load_real_test()
    print(f"train {Xtr.shape} (synth {len(ysyn)}, real variants {len(yreal)} "
          f"from {n_real_crops} crops, cut variants {len(ycut)}), "
          f"real test {Xtest.shape} ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(23)
    model = CNN(len(CLASSES), rng)
    v3 = np.load(os.path.join(HERE, "model_cnn.npz"))
    model.params = [v3[k].astype(np.float32)
                    for k in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")]
    (model.W1, model.b1, model.W2, model.b2,
     model.W3, model.b3, model.W4, model.b4) = model.params
    base_top1, base_top3 = evaluate(model, Xtest, ytest)
    print(f"v3 start: held-out top1 {base_top1*100:.1f}% top3 {base_top3*100:.1f}%",
          flush=True)

    m = [np.zeros_like(p) for p in model.params]
    v = [np.zeros_like(p) for p in model.params]
    step = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        lr = LR * (0.6 ** (epoch - 1))
        order = rng.permutation(len(ytr))
        total_loss, seen = 0.0, 0
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            xb = Xtr[idx].astype(np.float32) / 255.0
            yb = ytr[idx]
            xb = xb * (rng.random(xb.shape, dtype=np.float32) > 0.05)
            logits, cache = model.forward(xb, train=True, rng=rng)
            probs = softmax(logits)
            total_loss += float(-np.log(probs[np.arange(len(yb)), yb] + 1e-9).sum())
            seen += len(yb)
            dz = probs.copy()
            dz -= 0.03 / len(CLASSES)
            dz[np.arange(len(yb)), yb] -= 0.97
            dz /= len(yb)
            grads = model.backward(dz, cache)
            for i in (0, 2, 4, 6):
                grads[i] = grads[i] + 1e-4 * model.params[i]
            step += 1
            for i in range(len(model.params)):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                model.params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / \
                    (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
            (model.W1, model.b1, model.W2, model.b2,
             model.W3, model.b3, model.W4, model.b4) = model.params
        top1, top3 = evaluate(model, Xtest, ytest)
        history.append({"epoch": epoch, "real_top1": round(top1, 4),
                        "real_top3": round(top3, 4)})
        print(f"epoch {epoch} loss {total_loss/seen:.4f} held-out top1 "
              f"{top1*100:.1f}% top3 {top3*100:.1f}% ({time.time()-t0:.0f}s)",
              flush=True)
        model.save(os.path.join(HERE, "model_cnn_v4.npz"))
        model.save(os.path.join(HERE, f"model_cnn_v4_epoch{epoch}.npz"))

    report = {
        "model": "v3 CNN fine-tuned with cut-robustness augmentation",
        "classes": len(CLASSES),
        "train_images": int(len(ytr)),
        "synthetic_train_images": int(len(ysyn)),
        "real_train_crops": int(n_real_crops),
        "real_train_classes": int(n_real_classes),
        "real_augmented_variants": int(len(yreal)),
        "cut_augmented_variants": int(len(ycut)),
        "epochs": EPOCHS,
        "history": history,
        "held_out_real": {"crops": int(len(ytest)),
                          "top1_accuracy": history[-1]["real_top1"],
                          "top3_accuracy": history[-1]["real_top3"]},
        "v3_held_out_real": {"top1_accuracy": round(base_top1, 4),
                             "top3_accuracy": round(base_top3, 4)},
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report_v4.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
