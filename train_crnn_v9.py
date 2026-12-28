"""Train v9 CRNN+CTC line readers (Early Brahmi + Sinhala handwriting).

Hasindu approved retrying the PyTorch CPU download for a larger
model; the runtime approval card timed out again and the download
did not complete, so v9 scales up the pure-NumPy CRNN instead
(channels 16/32/48 -> 24/48/64, proj 64 -> 96, GRU hidden 64 -> 96,
~2x parameters), initialised by expanding the v8 weights
(net2net-style overlap copy) and fine-tuned with more samples per
epoch, EMA weight averaging, and checkpoint selection on the same
validation splits as v8 (20 Brahmi train inscriptions / 50 real
handwriting train lines).  Held-out test data and Hasindu's photos
are never trained on.  Data pipelines and splits are reused from
train_crnn_v8.py unchanged.

Saves model_crnn_{brahmi,handwriting}_v9.npz (evaluate_v9.py decides
whether they replace the v8 defaults) and
training_report_v9_training.json.  Only numpy + Pillow needed.
"""
import json
import os
import time

import numpy as np

from crnn import CRNN, Adam, ctc_loss_and_grad
from labels import CLASSES as BRAHMI_CLASSES
from labels_handwriting import HANDWRITING_CLASSES
from train_crnn_v8 import (BrahmiData, HandwritingData, brahmi_val_fn,
                           ensure_width, handwriting_val_fn, make_batch)

HERE = os.path.dirname(os.path.abspath(__file__))
CHANNELS = (24, 48, 64)
PROJ = 96
HIDDEN = 96


def expand_from_v8(model, path, rng):
    """Copy v8 weights into the overlapping slice of the larger v9
    tensors; shrink the non-overlapping (new-unit) parts so the
    expanded model starts close to v8 behaviour."""
    old = CRNN.load(path)
    for key, tensor in model.p.items():
        src = old.p[key].data
        dst = tensor.data
        dst *= 0.01
        slices = tuple(slice(0, min(a, b))
                       for a, b in zip(dst.shape, src.shape))
        dst[slices] = src[slices]
        if key.endswith("_z_b") and dst.shape[0] > src.shape[0]:
            dst[src.shape[0]:] = 1.0
    # out_w rows are [forward hidden | backward hidden]: the backward
    # block moves when hidden grows, so re-place it explicitly.
    src = old.p["out_w"].data
    dst = model.p["out_w"].data
    old_h = src.shape[0] // 2
    dst[old_h:model.hidden] *= 0.01
    dst[model.hidden:model.hidden + old_h] = src[old_h:]
    model.class_indices = old.class_indices
    return model


def train_model(name, data, epochs, per_epoch, val_fn, seed=11,
                lr=2.0e-3, batch=16, ema_decay=0.995):
    rng = np.random.default_rng(seed)
    subset = data.class_subset
    model = CRNN(len(subset), seed=seed, channels=CHANNELS,
                 proj=PROJ, hidden=HIDDEN)
    expand_from_v8(model, os.path.join(HERE, f"model_crnn_{name}_v8.npz"),
                   rng)
    remap = {g: i for i, g in enumerate(subset)}
    opt = Adam(model.params(), lr=lr)
    ema = [p.data.copy() for p in model.params()]
    out_path = os.path.join(HERE, f"model_crnn_{name}_v9.npz")
    best = {"val_accuracy": -9e9}
    history = []

    def evaluate(tag, epoch):
        nonlocal best
        acc = val_fn(model)
        entry = {"epoch": epoch, "kind": tag,
                 "val_accuracy": round(acc, 4)}
        print(name, entry, flush=True)
        if acc > best["val_accuracy"]:
            best = {"val_accuracy": acc, "epoch": epoch, "kind": tag}
            model.save(out_path)
        return acc

    evaluate("init-expanded-v8", 0)
    for epoch in range(1, epochs + 1):
        if epoch == int(epochs * 0.55) + 1:
            opt.lr *= 0.4
        if epoch == int(epochs * 0.82) + 1:
            opt.lr *= 0.4
        t0 = time.time()
        # skip v8's clean-synthetic curriculum: weights already trained
        phase = 0.45 + 0.55 * epoch / epochs
        samples = [(ensure_width(a, s), s) for a, s in
                   (data.sample(rng, phase) for _ in range(per_epoch))]
        samples.sort(key=lambda s: s[0].shape[1])
        batches = [samples[i:i + batch]
                   for i in range(0, len(samples), batch)]
        rng.shuffle(batches)
        total_loss = 0.0
        for chunk in batches:
            images, targets, lengths = make_batch(chunk)
            targets = [[remap[t] for t in seq if t in remap]
                       for seq in targets]
            model.zero_grad()
            logits = model.forward(images)
            loss, dlogits = ctc_loss_and_grad(logits.data, targets, lengths)
            logits.grad = dlogits
            logits.backward()
            opt.step()
            for i, p in enumerate(model.params()):
                ema[i] = ema_decay * ema[i] + (1 - ema_decay) * p.data
            total_loss += loss * len(chunk)
        entry = {"epoch": epoch,
                 "loss": round(total_loss / per_epoch, 4),
                 "seconds": round(time.time() - t0, 1)}
        history.append(entry)
        print(name, entry, flush=True)
        if epoch % 2 == 0 or epoch == epochs:
            evaluate("raw", epoch)
            raw = [p.data.copy() for p in model.params()]
            for p, e in zip(model.params(), ema):
                p.data = e.copy()
            evaluate("ema", epoch)
            for p, r in zip(model.params(), raw):
                p.data = r
    return best, history


def main():
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    report_path = os.path.join(HERE, "training_report_v9_training.json")
    report = {}
    if os.path.exists(report_path):
        report = json.load(open(report_path, encoding="utf-8"))
    report["pytorch"] = (
        "download retried with user approval; runtime approval card "
        "timed out and wheel did not download, so v9 is a scaled-up "
        "pure-NumPy CRNN (numpy+Pillow only at run time)")
    report["architecture"] = {
        "channels": list(CHANNELS), "proj": PROJ, "hidden": HIDDEN,
        "init": "expanded from v8 weights", "ema_decay": 0.995}
    if which in ("both", "brahmi"):
        data = BrahmiData()
        best, history = train_model(
            "brahmi", data, epochs=42, per_epoch=896,
            val_fn=brahmi_val_fn(data))
        report["brahmi"] = {"best": best, "history": history,
                            "train_inscriptions": len(data.train),
                            "val_inscriptions": len(data.val),
                            "real_single_band_lines": len(data.real_lines),
                            "classes": len(data.class_subset)}
    if which in ("both", "handwriting"):
        data = HandwritingData()
        best, history = train_model(
            "handwriting", data, epochs=42, per_epoch=896,
            val_fn=handwriting_val_fn(data), seed=12)
        report["handwriting"] = {"best": best, "history": history,
                                 "train_lines": len(data.train_rows),
                                 "val_lines": len(data.val_rows),
                                 "classes": len(data.class_subset)}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote", report_path)


if __name__ == "__main__":
    main()
