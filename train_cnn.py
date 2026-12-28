"""Train a small CNN (pure numpy) for the sel-lipi classifier.

Architecture: 24x24 -> conv16 5x5 -> pool -> conv32 3x3 -> pool ->
dense256 -> 280 syllables.  A CNN is far more tolerant than the MLP to
the stroke position/thickness variation of hand-carved glyphs.

Training data is the same mix as train.py: synthetic stone-damaged
Brahmi glyphs + augmented real estampage crops (data/real/).
Held-out real crops (data/real_test/) are evaluated every epoch and
reported, but never trained on.  Weights are saved to model_cnn.npz;
inference is implemented in cnn.py with numpy only.
"""
import json
import os
import time
import numpy as np

from labels import CLASSES
from train import make_dataset, load_real, load_real_test, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 16
BATCH = 256


def im2col(x, kh, kw, pad):
    """x: (N,C,H,W) -> cols (N*H*W, C*kh*kw), output H,W = input H,W."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((n, h, w, c, kh, kw), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, :, :, i, j] = xp[:, :, i:i + h, j:j + w].transpose(0, 2, 3, 1)
    return cols.reshape(n * h * w, c * kh * kw)


def col2im(dcols, shape, kh, kw, pad):
    n, c, h, w = shape
    d = dcols.reshape(n, h, w, c, kh, kw)
    dxp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=dcols.dtype)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + h, j:j + w] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:pad + h, pad:pad + w]


def conv_forward(x, w, b, pad):
    """w: (F,C,kh,kw). Returns (out, cache)."""
    n, c, h, wd = x.shape
    f, _, kh, kw = w.shape
    cols = im2col(x, kh, kw, pad)
    out = cols @ w.reshape(f, -1).T + b
    out = out.reshape(n, h, wd, f).transpose(0, 3, 1, 2)
    return out, (x.shape, cols, w, pad)


def conv_backward(dout, cache):
    shape, cols, w, pad = cache
    n, c, h, wd = shape
    f, _, kh, kw = w.shape
    d = dout.transpose(0, 2, 3, 1).reshape(n * h * wd, f)
    dw = (d.T @ cols).reshape(w.shape)
    db = d.sum(axis=0)
    dcols = d @ w.reshape(f, -1)
    dx = col2im(dcols, shape, kh, kw, pad)
    return dx, dw, db


def pool_forward(x):
    n, c, h, w = x.shape
    xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, (x.shape, xr, out)


def pool_backward(dout, cache):
    shape, xr, out = cache
    n, c, h, w = shape
    mask = (xr == out[:, :, :, None, :, None])
    # split gradient evenly if ties (rare with floats)
    mask = mask / mask.sum(axis=(3, 5), keepdims=True)
    dxr = mask * dout[:, :, :, None, :, None]
    return dxr.reshape(shape)


class CNN:
    def __init__(self, n_out, rng):
        def w(shape, fan_in):
            return (rng.normal(0, np.sqrt(2 / fan_in), shape)).astype(np.float32)
        self.W1 = w((16, 1, 5, 5), 25); self.b1 = np.zeros(16, np.float32)
        self.W2 = w((32, 16, 3, 3), 16 * 9); self.b2 = np.zeros(32, np.float32)
        self.W3 = w((32 * 6 * 6, 256), 32 * 6 * 6); self.b3 = np.zeros(256, np.float32)
        self.W4 = w((256, n_out), 256); self.b4 = np.zeros(n_out, np.float32)
        self.params = [self.W1, self.b1, self.W2, self.b2,
                       self.W3, self.b3, self.W4, self.b4]

    def forward(self, x, train=False, rng=None):
        # x: (N,576) float32 in [0,1]
        n = len(x)
        img = x.reshape(n, 1, 24, 24)
        a1, c1 = conv_forward(img, self.W1, self.b1, pad=2)
        r1 = np.maximum(0, a1)
        p1, pc1 = pool_forward(r1)                    # 16x12x12
        a2, c2 = conv_forward(p1, self.W2, self.b2, pad=1)
        r2 = np.maximum(0, a2)
        p2, pc2 = pool_forward(r2)                    # 32x6x6
        flat = p2.reshape(n, -1)
        h_pre = flat @ self.W3 + self.b3
        h = np.maximum(0, h_pre)
        drop = np.ones_like(h)
        if train:
            drop = (rng.random(h.shape, dtype=np.float32) > 0.25) / 0.75
        hd = h * drop
        logits = hd @ self.W4 + self.b4
        cache = (c1, a1, pc1, c2, a2, pc2, flat, h_pre, drop, hd)
        return logits, cache

    def backward(self, dlogits, cache):
        c1, a1, pc1, c2, a2, pc2, flat, h_pre, drop, hd = cache
        dW4 = hd.T @ dlogits; db4 = dlogits.sum(axis=0)
        dh = (dlogits @ self.W4.T) * drop * (h_pre > 0)
        dW3 = flat.T @ dh; db3 = dh.sum(axis=0)
        dflat = dh @ self.W3.T
        dp2 = dflat.reshape(-1, 32, 6, 6)
        dr2 = pool_backward(dp2, pc2) * (a2 > 0)
        dp1, dW2, db2 = conv_backward(dr2, c2)
        dr1 = pool_backward(dp1, pc1) * (a1 > 0)
        _, dW1, db1 = conv_backward(dr1, c1)
        return [dW1, db1, dW2, db2, dW3, db3, dW4, db4]

    def predict_proba(self, X):
        probs = []
        for s in range(0, len(X), 512):
            xb = X[s:s + 512].astype(np.float32) / 255.0
            logits, _ = self.forward(xb)
            probs.append(softmax(logits))
        return np.concatenate(probs)

    def save(self, path):
        np.savez_compressed(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                            W3=self.W3, b3=self.b3, W4=self.W4, b4=self.b4)


def evaluate(model, X, y):
    probs = model.predict_proba(X)
    top1 = float((np.argmax(probs, 1) == y).mean())
    top3 = float(np.mean([y[i] in np.argsort(probs[i])[::-1][:3]
                           for i in range(len(y))]))
    return top1, top3


def main():
    t0 = time.time()
    print("generating synthetic + real training data...", flush=True)
    Xsyn, ysyn = make_dataset(40, seed=42)
    Xva, yva = make_dataset(20, seed=999)
    Xreal, yreal, n_real_crops, n_real_classes = load_real(target_per_class=120)
    Xtr = np.concatenate([Xsyn, Xreal]); ytr = np.concatenate([ysyn, yreal])
    Xtest, ytest = load_real_test()
    print(f"train {Xtr.shape} (real crops {n_real_crops}, classes "
          f"{n_real_classes}), synth val {Xva.shape}, real test "
          f"{None if Xtest is None else Xtest.shape} ({time.time()-t0:.0f}s)",
          flush=True)

    rng = np.random.default_rng(11)
    model = CNN(len(CLASSES), rng)
    m = [np.zeros_like(p) for p in model.params]
    v = [np.zeros_like(p) for p in model.params]
    step = 0
    history = []
    best_real = -1.0
    for epoch in range(1, EPOCHS + 1):
        lr = 0.002 * (0.55 ** (epoch // 6))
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
            # weight decay on weight matrices only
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
        synth_top1, _ = evaluate(model, Xva, yva)
        if Xtest is not None:
            real_top1, real_top3 = evaluate(model, Xtest, ytest)
        else:
            real_top1 = real_top3 = float("nan")
        history.append({"epoch": epoch, "synth_top1": round(synth_top1, 4),
                        "real_top1": round(real_top1, 4),
                        "real_top3": round(real_top3, 4)})
        print(f"epoch {epoch:2d} loss {total_loss/seen:.4f} "
              f"synth {synth_top1*100:.1f}% real top1 {real_top1*100:.1f}% "
              f"top3 {real_top3*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
        model.save(os.path.join(HERE, "model_cnn.npz"))
        if real_top1 > best_real:
            best_real = real_top1
            model.save(os.path.join(HERE, "model_cnn_best.npz"))

    report = {
        "model": "CNN 24x24 -> conv16 -> conv32 -> dense256 -> 280",
        "classes": len(CLASSES),
        "train_images": int(len(ytr)),
        "real_train_crops": int(n_real_crops),
        "real_train_classes": int(n_real_classes),
        "real_augmented_variants": int(len(yreal)),
        "epochs": EPOCHS,
        "history": history,
        "final_synth_val_top1": history[-1]["synth_top1"],
        "held_out_real": {
            "crops": int(len(ytest)) if ytest is not None else 0,
            "top1_accuracy": history[-1]["real_top1"],
            "top3_accuracy": history[-1]["real_top3"],
        },
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report_cnn.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
