"""Train the sel-lipi syllable classifier.

v1 training data is SYNTHETIC: Brahmi glyphs rendered from the Noto Sans
Brahmi font, then damaged stone-style (erosion, pitting, rotation, grain).
That teaches the letter shapes, but a real weathered inscription photo is
harder. To improve on real stone, drop labelled real crops into

    data/real/<class_id>/*.png      e.g. data/real/ma/001.png

(class ids are in labels.py, e.g. ka, ki, ma, v_a) and re-run this script;
real crops are augmented into class-balanced variants (about 140 per
represented class) and mixed with the synthetic data.  Held-out real crops
under data/real_test/ (whole inscriptions never trained on) are evaluated
at the end and reported separately from synthetic validation.

Model: MLP 576 -> 256 -> 280, trained with Adam in pure numpy.
Only dependencies: numpy, Pillow.
"""
import json
import os
import time
import numpy as np
from PIL import Image

from labels import CLASSES
from common import IMG, render_glyph, augment, augment_real, normalize_crop

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PER_CLASS = 55
VAL_PER_CLASS = 20
EPOCHS = 16
BATCH = 512
HIDDEN = 256


def make_dataset(per_class, seed):
    rng = np.random.default_rng(seed)
    base = [render_glyph(c["brahmi"]) for c in CLASSES]
    X = np.empty((per_class * len(CLASSES), IMG * IMG), dtype=np.uint8)
    y = np.empty(per_class * len(CLASSES), dtype=np.int64)
    i = 0
    for ci, glyph in enumerate(base):
        for _ in range(per_class):
            vec = normalize_crop(augment(glyph, rng))
            X[i] = (vec * 255).astype(np.uint8)
            y[i] = ci
            i += 1
    return X, y


def _real_items(root_name):
    root = os.path.join(HERE, "data", root_name)
    if not os.path.isdir(root):
        return []
    id_to_idx = {c["id"]: i for i, c in enumerate(CLASSES)}
    items = []
    for cid in sorted(os.listdir(root)):
        if cid not in id_to_idx:
            print(f"  skipping unknown class folder: {cid}")
            continue
        folder = os.path.join(root, cid)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                items.append((os.path.join(folder, name), id_to_idx[cid]))
    return items


def load_real(target_per_class=140, seed=123):
    """Real labelled crops, augmented to a class-balanced variant set."""
    items = _real_items("real")
    if not items:
        return None, None, 0, 0
    from collections import Counter
    counts = Counter(y for _, y in items)
    rng = np.random.default_rng(seed)
    vecs, labels = [], []
    for path, y in items:
        img = Image.open(path).convert("L")
        vecs.append((normalize_crop(img) * 255).astype(np.uint8))
        labels.append(y)
        repeats = int(np.clip(round(target_per_class / counts[y]), 2, 80))
        for _ in range(repeats):
            vec = normalize_crop(augment_real(img, rng))
            vecs.append((vec * 255).astype(np.uint8))
            labels.append(y)
    return np.stack(vecs), np.array(labels, dtype=np.int64), len(items), len(counts)


def load_real_test():
    items = _real_items("real_test")
    if not items:
        return None, None
    vecs = [(normalize_crop(Image.open(path)) * 255).astype(np.uint8)
            for path, _ in items]
    return np.stack(vecs), np.array([y for _, y in items], dtype=np.int64)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    t0 = time.time()
    print(f"{len(CLASSES)} classes, generating synthetic stone-damaged glyphs...")
    Xtr, ytr = make_dataset(TRAIN_PER_CLASS, seed=42)
    Xva, yva = make_dataset(VAL_PER_CLASS, seed=999)  # unseen damage seed
    Xreal, yreal, n_real_crops, n_real_classes = load_real()
    if Xreal is not None:
        print(f"adding {len(yreal)} augmented variants of {n_real_crops} "
              f"real crops ({n_real_classes} classes)")
        Xtr = np.concatenate([Xtr, Xreal])
        ytr = np.concatenate([ytr, yreal])
    print(f"train {Xtr.shape}, val {Xva.shape}  ({time.time()-t0:.0f}s)")

    rng = np.random.default_rng(7)
    n_in, n_out = IMG * IMG, len(CLASSES)
    W1 = (rng.normal(0, np.sqrt(2 / n_in), (n_in, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = (rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, n_out))).astype(np.float32)
    b2 = np.zeros(n_out, dtype=np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0

    def accuracy(X, y):
        correct = 0
        for s in range(0, len(y), 1024):
            xb = X[s:s + 1024].astype(np.float32) / 255.0
            h = np.maximum(0, xb @ W1 + b1)
            correct += int((np.argmax(h @ W2 + b2, axis=1) == y[s:s + 1024]).sum())
        return correct / len(y)

    for epoch in range(1, EPOCHS + 1):
        lr = 0.0025 * (0.55 ** (epoch // 6))
        order = rng.permutation(len(ytr))
        total_loss, seen = 0.0, 0
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            xb = Xtr[idx].astype(np.float32) / 255.0
            yb = ytr[idx]
            # dropout on input pixels: extra erosion robustness
            xb = xb * (rng.random(xb.shape, dtype=np.float32) > 0.06)
            h_pre = xb @ W1 + b1
            h = np.maximum(0, h_pre)
            h_drop = (rng.random(h.shape, dtype=np.float32) > 0.15) / 0.85
            hd = h * h_drop
            probs = softmax(hd @ W2 + b2)
            total_loss += float(-np.log(probs[np.arange(len(yb)), yb] + 1e-9).sum())
            seen += len(yb)
            dz = probs.copy()
            dz -= 0.03 / n_out          # label smoothing (noisy alignments)
            dz[np.arange(len(yb)), yb] -= 0.97
            dz /= len(yb)
            gW2 = hd.T @ dz + 1e-4 * W2
            gb2 = dz.sum(axis=0)
            dh = (dz @ W2.T) * h_drop * (h_pre > 0)
            gW1 = xb.T @ dh + 1e-4 * W1
            gb1 = dh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            step += 1
            for i in range(4):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                m_hat = m[i] / (1 - 0.9 ** step)
                v_hat = v[i] / (1 - 0.999 ** step)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            W1, b1, W2, b2 = params
        if epoch % 2 == 0 or epoch == EPOCHS:
            acc = accuracy(Xva, yva)
            print(f"epoch {epoch:2d}  loss {total_loss/seen:.4f}  "
                  f"val_acc {acc*100:.2f}%  ({time.time()-t0:.0f}s)", flush=True)
            np.savez_compressed(os.path.join(HERE, "model.npz"),
                                W1=W1, b1=b1, W2=W2, b2=b2)  # checkpoint

    val_acc = accuracy(Xva, yva)
    Xtest, ytest = load_real_test()
    real_test = None
    if Xtest is not None:
        probs_all = []
        for s0 in range(0, len(ytest), 1024):
            xb = Xtest[s0:s0 + 1024].astype(np.float32) / 255.0
            probs_all.append(softmax(np.maximum(0, xb @ W1 + b1) @ W2 + b2))
        probs_all = np.concatenate(probs_all)
        real_test = {
            "crops": int(len(ytest)),
            "classes": int(len(set(ytest.tolist()))),
            "top1_accuracy": round(float((np.argmax(probs_all, 1) == ytest).mean()), 4),
            "top3_accuracy": round(float(np.mean(
                [ytest[i] in np.argsort(probs_all[i])[::-1][:3]
                 for i in range(len(ytest))])), 4),
        }
        print("held-out real:", real_test)
    # top confusions on validation
    preds = []
    for s in range(0, len(yva), 1024):
        xb = Xva[s:s + 1024].astype(np.float32) / 255.0
        h = np.maximum(0, xb @ W1 + b1)
        preds.append(np.argmax(h @ W2 + b2, axis=1))
    preds = np.concatenate(preds)
    confusions = {}
    for true_i, pred_i in zip(yva, preds):
        if true_i != pred_i:
            key = (CLASSES[true_i]["roman"], CLASSES[pred_i]["roman"])
            confusions[key] = confusions.get(key, 0) + 1
    top_conf = sorted(confusions.items(), key=lambda kv: -kv[1])[:10]

    np.savez_compressed(os.path.join(HERE, "model.npz"),
                        W1=W1, b1=b1, W2=W2, b2=b2)
    report = {
        "classes": len(CLASSES),
        "train_images": int(len(ytr)),
        "val_images": int(len(yva)),
        "val_accuracy_synthetic": round(float(val_acc), 4),
        "real_train_crops": int(n_real_crops),
        "real_train_classes": int(n_real_classes),
        "real_augmented_variants": int(len(yreal)) if yreal is not None else 0,
        "held_out_real": real_test,
        "note": "Synthetic validation and held-out REAL estampage crops are "
                "reported separately. Real held-out inscriptions were not "
                "trained on. Weathered rock photos are harder than "
                "estampages and will score lower.",
        "top_confusions_true_to_pred": [[f"{a}->{b}", n] for (a, b), n in top_conf],
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved model.npz")


if __name__ == "__main__":
    main()
