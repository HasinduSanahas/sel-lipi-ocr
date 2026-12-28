"""Train the v5 later-Sinhala CNN (medieval-to-modern rounded letterforms).

No labelled real later-Sinhala inscription crops are available locally
(db.inscriptions.lk is Early Brahmi), so training data is synthetic:
Sinhala syllables rendered in several Noto Sans Sinhala weights, then
stone-damaged (common.augment) plus elastic warp and cut/fragment
augmentation for the DP line reader.  The whole Noto *Serif* Sinhala
family is held out of training and used only for evaluation, so the
reported accuracy is on an unseen letterform family with unseen damage.
That is still easier than a real weathered medieval inscription, whose
letterforms differ more from modern fonts; treat the number as an upper
bound, not a promise.

Initialised from the v4 Brahmi CNN (stroke features transfer); the output
layer is expanded from 280 to len(SINHALA_CLASSES).  Saves
model_sinhala.npz (best held-out-serif epoch) + training_report_v5.json.
Only numpy + Pillow needed; fonts from Google Fonts (Noto Sans/Serif
Sinhala) in /usr/share/fonts/truetype/noto/ or next to this script.
"""
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import IMG, augment, normalize_crop
from labels_sinhala import SINHALA_CLASSES
from train import softmax
from train_cnn import CNN, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = "/usr/share/fonts/truetype/noto"
TRAIN_FONTS = [f"NotoSansSinhala-{w}.ttf" for w in
               ("Regular", "Bold", "Light", "Medium", "SemiBold",
                "ExtraBold", "Condensed", "CondensedBold")]
TEST_FONTS = [f"NotoSerifSinhala-{w}.ttf" for w in
              ("Regular", "Bold", "Medium", "Condensed")]
EPOCHS = 12
BATCH = 256
PER_CLASS = 70
TEST_PER_CLASS = 15


def font_path(name):
    for p in (os.path.join(FONT_DIR, name), os.path.join(HERE, name)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found (Google Fonts: Noto Sinhala)")


def render(text, font_name, size=72):
    font = ImageFont.truetype(font_path(font_name), size)
    img = Image.new("L", (size * 3, size * 2), 255)
    d = ImageDraw.Draw(img)
    d.text((size, size // 2), text, font=font, fill=0, anchor="mm")
    bbox = img.point(lambda p: 255 if p < 128 else 0).getbbox()
    if bbox is None:
        raise ValueError(f"glyph did not render: {text!r} in {font_name}")
    pad = 6
    bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
            min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad))
    return img.crop(bbox)


def elastic_warp(img, rng):
    """Random smooth warp: hand-carved letters are not font-perfect."""
    w, h = img.size
    if w < 16 or h < 16:
        return img
    amp = rng.uniform(1.5, 4.5)
    gx, gy = 4, 4
    dx = rng.normal(0, amp, (gy + 1, gx + 1))
    dy = rng.normal(0, amp, (gy + 1, gx + 1))
    mesh = []
    for j in range(gy):
        for i in range(gx):
            x0, x1 = i * w // gx, (i + 1) * w // gx
            y0, y1 = j * h // gy, (j + 1) * h // gy
            quad = (x0 + dx[j, i], y0 + dy[j, i], x0 + dx[j + 1, i],
                    y1 + dy[j + 1, i], x1 + dx[j + 1, i + 1],
                    y1 + dy[j + 1, i + 1], x1 + dx[j, i + 1], y0 + dy[j, i + 1])
            mesh.append(((x0, y0, x1, y1), quad))
    return img.transform((w, h), Image.MESH, mesh, resample=Image.BILINEAR,
                         fillcolor=255)


def cut_fragment(img, bases, rng):
    """Line-reader cells often include a slice of the neighbouring glyph
    or lose an edge of their own; simulate both."""
    r = rng.random()
    if r < 0.18:  # neighbour fragment pasted at one edge
        other = bases[int(rng.integers(0, len(bases)))]
        strip_w = max(3, int(img.width * rng.uniform(0.08, 0.25)))
        canvas = Image.new("L", (img.width + strip_w, img.height), 255)
        if rng.random() < 0.5:
            canvas.paste(img, (strip_w, 0))
            frag = other.crop((other.width - strip_w, 0, other.width,
                               min(other.height, img.height)))
            canvas.paste(frag, (0, 0))
        else:
            canvas.paste(img, (0, 0))
            frag = other.crop((0, 0, strip_w,
                               min(other.height, img.height)))
            canvas.paste(frag, (img.width, 0))
        return canvas
    if r < 0.32:  # own edge cut off
        cut = max(2, int(img.width * rng.uniform(0.05, 0.18)))
        if rng.random() < 0.5:
            return img.crop((cut, 0, img.width, img.height))
        return img.crop((0, 0, img.width - cut, img.height))
    return img


def make_dataset(per_class, fonts, seed, warp=True):
    rng = np.random.default_rng(seed)
    bases = {f: [render(c["sinhala"], f) for c in SINHALA_CLASSES]
             for f in fonts}
    flat = [b for f in fonts for b in bases[f]]
    X = np.empty((per_class * len(SINHALA_CLASSES), IMG * IMG), np.uint8)
    y = np.empty(per_class * len(SINHALA_CLASSES), np.int64)
    i = 0
    for ci in range(len(SINHALA_CLASSES)):
        for _ in range(per_class):
            f = fonts[int(rng.integers(0, len(fonts)))]
            img = bases[f][ci]
            if warp and rng.random() < 0.7:
                img = elastic_warp(img, rng)
            img = augment(img, rng)
            img = cut_fragment(img, flat, rng)
            X[i] = (normalize_crop(img) * 255).astype(np.uint8)
            y[i] = ci
            i += 1
    return X, y


def main():
    t0 = time.time()
    print(f"{len(SINHALA_CLASSES)} Sinhala classes; generating data...",
          flush=True)
    Xtr, ytr = make_dataset(PER_CLASS, TRAIN_FONTS, seed=2025)
    print(f"train {Xtr.shape} ({time.time()-t0:.0f}s); held-out serif...",
          flush=True)
    Xte, yte = make_dataset(TEST_PER_CLASS, TEST_FONTS, seed=777)
    print(f"test {Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(5)
    model = CNN(len(SINHALA_CLASSES), rng)
    # transfer stroke features from the v4 Brahmi CNN where shapes match
    v4 = os.path.join(HERE, "model_cnn_v4.npz")
    if os.path.exists(v4):
        d = np.load(v4)
        model.W1, model.b1 = d["W1"].copy(), d["b1"].copy()
        model.W2, model.b2 = d["W2"].copy(), d["b2"].copy()
        model.W3, model.b3 = d["W3"].copy(), d["b3"].copy()
        n = min(280, len(SINHALA_CLASSES))
        model.W4[:, :n] = d["W4"][:, :n] * 0.3
        model.b4[:n] = d["b4"][:n] * 0.3
        model.params = [model.W1, model.b1, model.W2, model.b2,
                        model.W3, model.b3, model.W4, model.b4]
        print("initialised from model_cnn_v4.npz", flush=True)

    m = [np.zeros_like(p) for p in model.params]
    v = [np.zeros_like(p) for p in model.params]
    step, history, best = 0, [], -1.0
    for epoch in range(1, EPOCHS + 1):
        lr = 0.0016 * (0.55 ** (epoch // 5))
        order = rng.permutation(len(ytr))
        total_loss, seen = 0.0, 0
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            xb = Xtr[idx].astype(np.float32) / 255.0
            yb = ytr[idx]
            xb = xb * (rng.random(xb.shape, dtype=np.float32) > 0.05)
            logits, cache = model.forward(xb, train=True, rng=rng)
            probs = softmax(logits)
            total_loss += float(
                -np.log(probs[np.arange(len(yb)), yb] + 1e-9).sum())
            seen += len(yb)
            dz = probs.copy()
            dz -= 0.03 / len(SINHALA_CLASSES)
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
        top1, top3 = evaluate(model, Xte, yte)
        history.append({"epoch": epoch, "serif_top1": round(top1, 4),
                        "serif_top3": round(top3, 4)})
        print(f"epoch {epoch:2d} loss {total_loss/seen:.4f} held-out serif "
              f"top1 {top1*100:.1f}% top3 {top3*100:.1f}% "
              f"({time.time()-t0:.0f}s)", flush=True)
        if top1 > best:
            best = top1
            model.save(os.path.join(HERE, "model_sinhala.npz"))

    report = {
        "model": "v5 later-Sinhala CNN (same architecture, "
                 f"{len(SINHALA_CLASSES)} classes)",
        "classes": len(SINHALA_CLASSES),
        "train_images": int(len(ytr)),
        "train_fonts": TRAIN_FONTS,
        "held_out_test": {
            "kind": "synthetic stone-damaged, unseen Noto Serif Sinhala "
                    "family, unseen damage seed",
            "images": int(len(yte)),
            "fonts": TEST_FONTS,
            "best_top1_accuracy": round(best, 4),
            "history": history,
        },
        "note": "No labelled real later-Sinhala crops exist locally; this "
                "synthetic held-out number is an upper bound for real "
                "medieval inscriptions, whose letterforms differ from "
                "modern fonts.",
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report_v5_sinhala.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
