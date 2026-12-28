"""Train the v6 Sinhala handwriting CNN (syllables + maths symbols).

Real labelled Sinhala handwriting crops are not available locally (the
known public sets are Kaggle-gated character sets or line-level form
datasets, neither usable as labelled syllable crops here), so training
data is synthetic handwriting-style: Sinhala syllables rendered in Noto
Sans Sinhala weights and maths/Latin/digit symbols in DejaVu / Noto Math,
then heavy handwriting augmentation -- strong elastic warp, slant/shear,
rotation, aspect change, pen stroke thinning/thickening, ink breaks,
blur, contrast and paper noise -- plus cut/fragment augmentation for the
DP line reader.  Hasindu's sticky-note photo is NOT trained on; it is a
held-out real test only.

Held-out test: unseen Noto Serif Sinhala family + unseen Liberation
symbol fonts, unseen augmentation seed.  That is still easier than real
handwriting (real letterforms, joins and writer habits differ more), so
treat the number as an upper bound.

Initialised from the v5 later-Sinhala CNN; output layer expanded from
457 to len(HANDWRITING_CLASSES).  Saves model_handwriting.npz (best
held-out epoch) + training_report_v6_handwriting.json.
Only numpy + Pillow needed.
"""
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import IMG, normalize_crop
from labels_handwriting import HANDWRITING_CLASSES, N_SINHALA
from train import softmax
from train_cnn import CNN, evaluate
from train_sinhala import cut_fragment, elastic_warp, font_path, render

HERE = os.path.dirname(os.path.abspath(__file__))
SINHALA_TRAIN_FONTS = [f"NotoSansSinhala-{w}.ttf" for w in
                       ("Regular", "Bold", "Light", "Medium", "SemiBold",
                        "ExtraBold", "Condensed", "CondensedBold")]
SINHALA_TEST_FONTS = [f"NotoSerifSinhala-{w}.ttf" for w in
                      ("Regular", "Bold", "Medium", "Condensed")]
SYMBOL_TRAIN_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                      "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
                      "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf"]
SYMBOL_TEST_FONTS = ["/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"]
EPOCHS = 10
BATCH = 256
PER_CLASS = 55          # Sinhala syllables
PER_SYMBOL = 220        # symbols are few classes but common in notes
TEST_PER_CLASS = 12
TEST_PER_SYMBOL = 40


def render_symbol(text, font_file, size=72):
    font = ImageFont.truetype(font_file, size)
    img = Image.new("L", (size * 3, size * 2), 255)
    d = ImageDraw.Draw(img)
    d.text((size, size // 2), text, font=font, fill=0, anchor="mm")
    bbox = img.point(lambda p: 255 if p < 128 else 0).getbbox()
    if bbox is None:
        raise ValueError(f"symbol did not render: {text!r} in {font_file}")
    pad = 6
    bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
            min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad))
    return img.crop(bbox)


def handwriting_augment(img, rng):
    """Pen-on-paper look: slant, warp, stroke weight, ink breaks."""
    img = img.copy()
    # aspect + size variation (writers stretch/compress letters)
    img = img.resize((max(8, round(img.width * rng.uniform(0.72, 1.3))),
                      max(8, round(img.height * rng.uniform(0.8, 1.2)))),
                     Image.BILINEAR)
    if rng.random() < 0.85:
        img = elastic_warp(img, rng)
        if rng.random() < 0.5:  # second, stronger warp pass
            img = elastic_warp(img, rng)
    # slant (handwriting lean) + rotation
    shear = rng.uniform(-0.38, 0.38)
    img = img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0),
                        resample=Image.BILINEAR, fillcolor=255)
    img = img.rotate(rng.uniform(-13, 13), resample=Image.BILINEAR,
                     fillcolor=255, expand=True)
    r = rng.random()
    if r < 0.30:      # thin pen stroke
        img = img.filter(ImageFilter.MaxFilter(3))
        if rng.random() < 0.4:
            img = img.filter(ImageFilter.MaxFilter(3))
    elif r < 0.45:    # heavy pen / marker
        img = img.filter(ImageFilter.MinFilter(3))
    # ink breaks: erase small bands/blobs
    arr = np.asarray(img).astype(np.float32)
    if rng.random() < 0.35:
        for _ in range(rng.integers(1, 5)):
            cy, cx = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
            rad = rng.integers(1, 5)
            y0, y1 = max(0, cy - rad), min(arr.shape[0], cy + rad)
            x0, x1 = max(0, cx - rad), min(arr.shape[1], cx + rad)
            arr[y0:y1, x0:x1] = np.maximum(arr[y0:y1, x0:x1],
                                           rng.uniform(190, 255))
    # pen ink is rarely pure black; paper is rarely pure white
    contrast = rng.uniform(0.45, 1.0)
    arr = 255.0 - (255.0 - arr) * contrast
    arr = arr + rng.normal(0, rng.uniform(3, 16), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4)))
    return img


def make_dataset(seed, sinhala_fonts, symbol_fonts, per_class, per_symbol):
    rng = np.random.default_rng(seed)
    bases = {}
    for f in sinhala_fonts:
        bases[f] = [render(c["sinhala"], f)
                    for c in HANDWRITING_CLASSES[:N_SINHALA]]
    for f in symbol_fonts:
        bases[f] = [render_symbol(c["render"], f)
                    for c in HANDWRITING_CLASSES[N_SINHALA:]]
    flat = [b for f in sinhala_fonts for b in bases[f]]
    counts = [per_class] * N_SINHALA + \
        [per_symbol] * (len(HANDWRITING_CLASSES) - N_SINHALA)
    X = np.empty((sum(counts), IMG * IMG), np.uint8)
    y = np.empty(sum(counts), np.int64)
    i = 0
    for ci, n in enumerate(counts):
        fonts = sinhala_fonts if ci < N_SINHALA else symbol_fonts
        for _ in range(n):
            f = fonts[int(rng.integers(0, len(fonts)))]
            img = bases[f][ci if ci < N_SINHALA else ci - N_SINHALA]
            img = handwriting_augment(img, rng)
            img = cut_fragment(img, flat, rng)
            X[i] = (normalize_crop(img) * 255).astype(np.uint8)
            y[i] = ci
            i += 1
    order = rng.permutation(len(y))
    return X[order], y[order]


def main():
    t0 = time.time()
    print(f"{len(HANDWRITING_CLASSES)} handwriting classes "
          f"({N_SINHALA} Sinhala + {len(HANDWRITING_CLASSES)-N_SINHALA} "
          f"symbols); generating data...", flush=True)
    Xtr, ytr = make_dataset(2026, SINHALA_TRAIN_FONTS, SYMBOL_TRAIN_FONTS,
                            PER_CLASS, PER_SYMBOL)
    print(f"train {Xtr.shape} ({time.time()-t0:.0f}s); held-out...",
          flush=True)
    Xte, yte = make_dataset(888, SINHALA_TEST_FONTS, SYMBOL_TEST_FONTS,
                            TEST_PER_CLASS, TEST_PER_SYMBOL)
    print(f"test {Xte.shape} ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(6)
    model = CNN(len(HANDWRITING_CLASSES), rng)
    v5 = os.path.join(HERE, "model_sinhala.npz")
    if os.path.exists(v5):
        d = np.load(v5)
        model.W1, model.b1 = d["W1"].copy(), d["b1"].copy()
        model.W2, model.b2 = d["W2"].copy(), d["b2"].copy()
        model.W3, model.b3 = d["W3"].copy(), d["b3"].copy()
        model.W4[:, :N_SINHALA] = d["W4"] * 0.5
        model.b4[:N_SINHALA] = d["b4"] * 0.5
        model.params = [model.W1, model.b1, model.W2, model.b2,
                        model.W3, model.b3, model.W4, model.b4]
        print("initialised from model_sinhala.npz", flush=True)

    m = [np.zeros_like(p) for p in model.params]
    v = [np.zeros_like(p) for p in model.params]
    step, history, best = 0, [], -1.0
    for epoch in range(1, EPOCHS + 1):
        lr = 0.0014 * (0.55 ** (epoch // 4))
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
            dz -= 0.03 / len(HANDWRITING_CLASSES)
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
        sym = yte >= N_SINHALA
        s_top1, s_top3 = evaluate(model, Xte[sym], yte[sym])
        history.append({"epoch": epoch, "heldout_top1": round(top1, 4),
                        "heldout_top3": round(top3, 4),
                        "symbol_top1": round(s_top1, 4),
                        "symbol_top3": round(s_top3, 4)})
        print(f"epoch {epoch:2d} loss {total_loss/seen:.4f} held-out "
              f"top1 {top1*100:.1f}% top3 {top3*100:.1f}% | symbols "
              f"top1 {s_top1*100:.1f}% top3 {s_top3*100:.1f}% "
              f"({time.time()-t0:.0f}s)", flush=True)
        if top1 > best:
            best = top1
            model.save(os.path.join(HERE, "model_handwriting.npz"))

    report = {
        "model": "v6 Sinhala handwriting CNN (same architecture, "
                 f"{len(HANDWRITING_CLASSES)} classes = {N_SINHALA} "
                 "Sinhala syllables + "
                 f"{len(HANDWRITING_CLASSES)-N_SINHALA} maths/Latin/"
                 "digit/symbol classes)",
        "classes": len(HANDWRITING_CLASSES),
        "train_images": int(len(ytr)),
        "train_data": "synthetic handwriting-style: Noto Sans Sinhala "
                      "weights + DejaVu/Noto Math symbols, heavy "
                      "elastic/slant/pen augmentation. No real "
                      "handwriting crops; sticky-note photo not trained on.",
        "held_out_test": {
            "kind": "synthetic handwriting-style, unseen Noto Serif "
                    "Sinhala + unseen Liberation symbol fonts, unseen seed",
            "images": int(len(yte)),
            "best_top1_accuracy": round(best, 4),
            "history": history,
        },
        "note": "Synthetic held-out number is an upper bound for real "
                "handwriting, whose letterforms/joins differ from fonts.",
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report_v6_handwriting.json"),
              "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
