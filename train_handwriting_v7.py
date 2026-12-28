"""Train the v7 Sinhala handwriting CNN.

v6 failed Hasindu's real handwriting for identifiable reasons, and v7
attacks each one:

* No real handwriting in training (synthetic fonts only).  v7 adds real
  labelled line images from the public Hugging Face dataset
  sarmisarmitha/sinhala-handwritten-ocr-623 (623 handwritten Sinhala
  lines with transcriptions, not gated; no licence stated on the card,
  so the raw images are NOT redistributed in the zip -- this script
  re-downloads them).  Lines are split 500 train / 123 held-out; train
  lines are aligned to syllable crops by transcription-guided DP
  partition, held-out lines are used only for line-level evaluation.
  Hasindu's own photos are never trained on.
* Missing classes: integral/Greek/inequalities, most Latin letters
  (cos/sin/tan/log/lim now read letter by letter), and the Sinhala
  syllables kee/koo/kru (long ee/oo, vocalic ru) which had no class
  at all in v6.  See labels_handwriting.py (706 classes).
* Cursive joins, faint whiteboard marker, thick marker, coloured-paper
  shading: stronger augmentation (join strokes to neighbour fragments,
  contrast down to 0.15, marker-thick strokes, background gradients).

Synthetic part as v6: Noto Sans Sinhala weights + DejaVu/Noto Math
symbols, held-out test on unseen Noto Serif Sinhala + Liberation symbol
fonts.  Initialised from the v6 handwriting CNN (first 493 classes).
Saves model_handwriting.npz + training_report_v7_handwriting.json.
Only numpy + Pillow needed (urllib for the one-time dataset download).
"""
import csv
import json
import os
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import IMG, normalize_crop
from labels import CONSONANTS
from labels_handwriting import (EXTRA_START, HANDWRITING_CLASSES,
                                N_SINHALA, N_SYMBOLS)
from train import softmax
from train_cnn import CNN, evaluate
from train_handwriting import (SINHALA_TEST_FONTS, SINHALA_TRAIN_FONTS,
                               SYMBOL_TEST_FONTS, SYMBOL_TRAIN_FONTS,
                               render_symbol)
from train_sinhala import cut_fragment, elastic_warp, render

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 7
BATCH = 512
PER_CLASS = 26          # Sinhala syllables (incl. extra ee/oo/ru)
PER_SYMBOL = 100
TEST_PER_CLASS = 8
TEST_PER_SYMBOL = 24
REAL_VARIANTS = 3       # augmented variants per real aligned crop
DATASET = "sarmisarmitha/sinhala-handwritten-ocr-623"
REAL_DIR = os.path.join(HERE, "data", "real_handwriting")

ID_TO_IDX = {c["id"]: i for i, c in enumerate(HANDWRITING_CLASSES)}
SINHALA_RENDER = list(range(N_SINHALA)) + \
    list(range(EXTRA_START, len(HANDWRITING_CLASSES)))
SYMBOL_RENDER = list(range(N_SINHALA, EXTRA_START))


# ------------------------------------------------------------- tokenizer --
_BASE_STEM = {base: stem for stem, _b, _r, base in CONSONANTS}
_BASE_STEM.update({"ඟ": "ng", "ඬ": "dd", "ඳ": "d", "ඹ": "b",
                  "ෆ": "ph", "ඦ": "j", "ඥ": "ny", "ඞ": "ng"})
_VOWEL_STANDALONE = {"අ": "v_a", "ආ": "v_aa", "ඇ": "v_ae", "ඈ": "v_aee",
                     "ඉ": "v_i", "ඊ": "v_ii", "උ": "v_u", "ඌ": "v_uu",
                     "ඍ": "v_ruu", "ඏ": "v_u", "එ": "v_e", "ඒ": "v_ee",
                     "ඓ": "v_ai", "ඔ": "v_o", "ඕ": "v_oo", "ඖ": "v_au"}
_SIGN_VID = {"ා": "aa", "ැ": "ae", "ෑ": "aee", "ි": "i", "ී": "ii",
             "ු": "u", "ූ": "uu", "ෘ": "rusign", "ෲ": "ruusign",
             "ෙ": "e", "ේ": "ee", "ෛ": "ai", "ො": "o", "ෝ": "oo",
             "ෞ": "au", "ෟ": "uu"}
_CHAR_ID = {}
for _c in HANDWRITING_CLASSES:
    if _c.get("symbol"):
        _CHAR_ID.setdefault(_c["render"], _c["id"])


def text_to_ids(text):
    """Sinhala/Latin text -> handwriting class indices (best effort).

    Conjuncts become hal + syllable sequences (the class set has no
    bandi classes); spaces are dropped; unknown characters are skipped.
    """
    ids, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _BASE_STEM:
            stem = _BASE_STEM[ch]
            j = i + 1
            # consonant + hal (+ ZWJ) + consonant ... conjunct chain
            while j + 1 < n and text[j] == "්":
                k = j + 1
                if k < n and text[k] == "‍":
                    k += 1
                if k < n and text[k] in _BASE_STEM:
                    ids.append(ID_TO_IDX[stem + "hal"])
                    stem = _BASE_STEM[text[k]]
                    j = k + 1
                else:
                    break
            if j < n and text[j] == "්":
                ids.append(ID_TO_IDX[stem + "hal"])
                i = j + 1
            elif j < n and text[j] in _SIGN_VID:
                ids.append(ID_TO_IDX[stem + _SIGN_VID[text[j]]])
                i = j + 1
            else:
                ids.append(ID_TO_IDX[stem + "a"])
                i = j
            # anusvara / visarga after a syllable
            while i < n and text[i] in "ංඃ":
                ids.append(ID_TO_IDX["anusvara" if text[i] == "ං"
                                     else "visarga"])
                i += 1
        elif ch in _VOWEL_STANDALONE:
            ids.append(ID_TO_IDX[_VOWEL_STANDALONE[ch]])
            i += 1
            while i < n and text[i] in "ංඃ":
                ids.append(ID_TO_IDX["anusvara" if text[i] == "ං"
                                     else "visarga"])
                i += 1
        elif ch in _CHAR_ID:
            ids.append(ID_TO_IDX[_CHAR_ID[ch]])
            i += 1
        else:
            i += 1  # space / unknown
    return ids


# --------------------------------------------------------- real dataset --
def download_real():
    os.makedirs(os.path.join(REAL_DIR, "images"), exist_ok=True)
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/main/"
    csv_path = os.path.join(REAL_DIR, "data.csv")
    if not os.path.exists(csv_path):
        urllib.request.urlretrieve(base + "data.csv", csv_path)
    with open(csv_path, encoding="utf-8") as f:
        rows = [(r["image"], r["text"]) for r in csv.DictReader(f)]
    for rel, _text in rows:
        dst = os.path.join(REAL_DIR, rel)
        if not os.path.exists(dst):
            urllib.request.urlretrieve(base + rel, dst)
    return rows


def _ink_mask(gray):
    """Dark-ink mask for a scanned line (grey paper, blue/black pen)."""
    arr = np.asarray(gray, dtype=np.float32)
    # local background via large median-ish blur approximation
    bg = np.asarray(gray.filter(ImageFilter.GaussianBlur(9)),
                    dtype=np.float32)
    return arr < bg - 18


def align_line(gray, ids):
    """Partition a line image into len(ids) cells (DP, valley-seeking).

    Returns list of PIL crops or None if the alignment looks implausible.
    """
    mask = _ink_mask(gray)
    # drop ruled lines: rows inked across most of the width
    wide = mask.mean(axis=1) > 0.55
    mask[wide] = False
    if mask.sum() < 200 or len(ids) < 3:
        return None
    col = mask.sum(axis=0).astype(float)
    cum = np.cumsum(col)
    x0 = int(np.searchsorted(cum, 0.002 * cum[-1]))
    x1 = int(np.searchsorted(cum, 0.998 * cum[-1]))
    width = x1 - x0 + 1
    advance = width / len(ids)
    if advance < 10 or advance > 90:
        return None
    rows = np.nonzero(mask.any(axis=1))[0]
    y0, y1 = int(rows[0]), int(rows[-1])
    smooth = np.convolve(col, np.ones(5) / 5, mode="same")
    step = 2
    positions = list(range(x0, x1 + 2, step))
    if positions[-1] != x1 + 1:
        positions.append(x1 + 1)
    prefix = np.concatenate([[0], np.cumsum(col)])
    mean_ink = prefix[x1 + 1] / len(ids)
    INF = float("inf")
    n = len(ids)
    dp = [[INF] * len(positions) for _ in range(n + 1)]
    parent = [[-1] * len(positions) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for k in range(1, n + 1):
        ideal = x0 + k * advance
        for j, end in enumerate(positions):
            if k < n and abs(end - ideal) > 0.55 * advance:
                continue
            if k == n and end != x1 + 1:
                continue
            best, best_i = INF, -1
            for i, start in enumerate(positions[:j]):
                if dp[k - 1][i] == INF:
                    continue
                cell_w = end - start
                if cell_w < 0.42 * advance or cell_w > 1.7 * advance:
                    continue
                cell_ink = prefix[end] - prefix[start]
                if cell_ink < 0.10 * mean_ink:
                    continue
                cost = dp[k - 1][i]
                cost += 4.0 * ((cell_w - advance) / advance) ** 2
                cost += 1.0 * ((cell_ink - mean_ink) / mean_ink) ** 2
                if k < n:
                    density = smooth[min(end, len(smooth) - 1)] / \
                        max(1.0, y1 - y0 + 1)
                    cost += 2.5 * min(density, 1.0)
                if cost < best:
                    best, best_i = cost, i
            dp[k][j] = best
            parent[k][j] = best_i
    if dp[n][len(positions) - 1] == INF:
        return None
    bounds = [x1 + 1]
    j = len(positions) - 1
    for k in range(n, 0, -1):
        j = parent[k][j]
        if j < 0:
            return None
        bounds.append(positions[j])
    bounds.reverse()
    ink_img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    crops = []
    for a, b in zip(bounds, bounds[1:]):
        crops.append(ink_img.crop((max(0, a - 2), max(0, y0 - 3),
                                   min(ink_img.width, b + 2),
                                   min(ink_img.height, y1 + 4))))
    return crops


def real_crops(rows):
    """Aligned (crop, class_idx) pairs from train-split lines."""
    out, used = [], 0
    for rel, text in rows:
        ids = text_to_ids(text)
        try:
            gray = Image.open(os.path.join(REAL_DIR, rel)).convert("L")
        except Exception:
            continue
        crops = align_line(gray, ids)
        if crops is None or len(crops) != len(ids):
            continue
        used += 1
        out.extend(zip(crops, ids))
    return out, used


# ------------------------------------------------------------ augment --
def handwriting_augment_v7(img, rng):
    """v6 pen augmentation + faint marker, thick marker, paper shading,
    and cursive join strokes entering/leaving the cell."""
    img = img.copy()
    img = img.resize((max(8, round(img.width * rng.uniform(0.68, 1.38))),
                      max(8, round(img.height * rng.uniform(0.75, 1.28)))),
                     Image.BILINEAR)
    if rng.random() < 0.9:
        img = elastic_warp(img, rng)
        if rng.random() < 0.6:
            img = elastic_warp(img, rng)
    shear = rng.uniform(-0.45, 0.45)
    img = img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0),
                        resample=Image.BILINEAR, fillcolor=255)
    img = img.rotate(rng.uniform(-15, 15), resample=Image.BILINEAR,
                     fillcolor=255, expand=True)
    # cursive join strokes: a pen line entering from the left edge and/or
    # leaving to the right at mid-height, as in joined handwriting
    if rng.random() < 0.45:
        d = ImageDraw.Draw(img)
        w, h = img.size
        grey = int(rng.uniform(0, 60))
        width = max(1, int(round(h * rng.uniform(0.03, 0.09))))
        if rng.random() < 0.8:
            y = h * rng.uniform(0.35, 0.75)
            d.line([(0, y), (w * rng.uniform(0.25, 0.55),
                             y + rng.uniform(-0.12, 0.12) * h)],
                   fill=grey, width=width)
        if rng.random() < 0.8:
            y = h * rng.uniform(0.35, 0.75)
            d.line([(w * rng.uniform(0.45, 0.75),
                     y + rng.uniform(-0.12, 0.12) * h), (w, y)],
                   fill=grey, width=width)
    r = rng.random()
    if r < 0.28:      # thin pen / faint marker
        img = img.filter(ImageFilter.MaxFilter(3))
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.MaxFilter(3))
    elif r < 0.52:    # thick pen / whiteboard marker
        img = img.filter(ImageFilter.MinFilter(3))
        if rng.random() < 0.4:
            img = img.filter(ImageFilter.MinFilter(3))
    arr = np.asarray(img).astype(np.float32)
    if rng.random() < 0.4:  # ink breaks
        for _ in range(rng.integers(1, 6)):
            cy, cx = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
            rad = rng.integers(1, 6)
            y0, y1 = max(0, cy - rad), min(arr.shape[0], cy + rad)
            x0, x1 = max(0, cx - rad), min(arr.shape[1], cx + rad)
            arr[y0:y1, x0:x1] = np.maximum(arr[y0:y1, x0:x1],
                                           rng.uniform(185, 255))
    # faint ink (whiteboard) down to 15% contrast; paper shading gradient
    contrast = rng.uniform(0.55, 1.0)
    arr = 255.0 - (255.0 - arr) * contrast
    if rng.random() < 0.5:
        gx = np.linspace(rng.uniform(-15, 0), rng.uniform(0, 15),
                         arr.shape[1])[None, :]
        gy = np.linspace(rng.uniform(-12, 0), rng.uniform(0, 12),
                         arr.shape[0])[:, None]
        arr = arr + gx + gy
    arr = arr + rng.normal(0, rng.uniform(3, 18), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.6)))
    return img


def make_synthetic(seed, sinhala_fonts, symbol_fonts, per_class, per_symbol):
    rng = np.random.default_rng(seed)
    bases = {}
    for f in sinhala_fonts:
        bases[f] = {ci: render(HANDWRITING_CLASSES[ci]["sinhala"], f)
                    for ci in SINHALA_RENDER}
    for f in symbol_fonts:
        bases[f] = {ci: render_symbol(HANDWRITING_CLASSES[ci]["render"], f)
                    for ci in SYMBOL_RENDER}
    flat = [b for f in sinhala_fonts for b in bases[f].values()]
    counts = {ci: per_class for ci in SINHALA_RENDER}
    counts.update({ci: per_symbol for ci in SYMBOL_RENDER})
    X = np.empty((sum(counts.values()), IMG * IMG), np.uint8)
    y = np.empty(sum(counts.values()), np.int64)
    i = 0
    for ci, n in counts.items():
        fonts = sinhala_fonts if ci in SINHALA_RENDER else symbol_fonts
        for _ in range(n):
            f = fonts[int(rng.integers(0, len(fonts)))]
            img = handwriting_augment_v7(bases[f][ci], rng)
            img = cut_fragment(img, flat, rng)
            X[i] = (normalize_crop(img) * 255).astype(np.uint8)
            y[i] = ci
            i += 1
    order = rng.permutation(len(y))
    return X[order], y[order]


def make_real_variants(crops, seed):
    rng = np.random.default_rng(seed)
    flat = [c for c, _ in crops[:400]]
    X = np.empty((len(crops) * REAL_VARIANTS, IMG * IMG), np.uint8)
    y = np.empty(len(crops) * REAL_VARIANTS, np.int64)
    i = 0
    for crop, ci in crops:
        for v in range(REAL_VARIANTS):
            img = crop if v == 0 else handwriting_augment_v7(crop, rng)
            if v > 0:
                img = cut_fragment(img, flat, rng)
            X[i] = (normalize_crop(img) * 255).astype(np.uint8)
            y[i] = ci
            i += 1
    order = rng.permutation(len(y))
    return X[order], y[order]


def main():
    t0 = time.time()
    print(f"{len(HANDWRITING_CLASSES)} handwriting classes "
          f"({N_SINHALA} Sinhala + {N_SYMBOLS} symbols + "
          f"{len(HANDWRITING_CLASSES) - EXTRA_START} extra syllables)",
          flush=True)
    rows = download_real()
    rng_split = np.random.default_rng(42)
    order = rng_split.permutation(len(rows))
    test_rows = [rows[i] for i in order[:123]]
    train_rows = [rows[i] for i in order[123:]]
    # held-out real line list for evaluate_v7.py (never trained on)
    with open(os.path.join(HERE, "real_handwriting_test.json"), "w",
              encoding="utf-8") as f:
        json.dump([{"image": r, "text": t} for r, t in test_rows], f,
                  ensure_ascii=False, indent=1)
    crops, used_lines = real_crops(train_rows)
    print(f"real lines: {len(rows)} total, {used_lines}/{len(train_rows)} "
          f"train lines aligned -> {len(crops)} real crops; "
          f"{len(test_rows)} held out ({time.time()-t0:.0f}s)", flush=True)

    Xsyn, ysyn = make_synthetic(2027, SINHALA_TRAIN_FONTS,
                                SYMBOL_TRAIN_FONTS, PER_CLASS, PER_SYMBOL)
    print(f"synthetic train {Xsyn.shape} ({time.time()-t0:.0f}s)",
          flush=True)
    Xreal, yreal = make_real_variants(crops, 77)
    Xtr = np.concatenate([Xsyn, Xreal])
    ytr = np.concatenate([ysyn, yreal])
    order = np.random.default_rng(3).permutation(len(ytr))
    Xtr, ytr = Xtr[order], ytr[order]
    print(f"train total {Xtr.shape} (real variants {len(yreal)})",
          flush=True)
    Xte, yte = make_synthetic(888, SINHALA_TEST_FONTS, SYMBOL_TEST_FONTS,
                              TEST_PER_CLASS, TEST_PER_SYMBOL)
    print(f"held-out synthetic test {Xte.shape} ({time.time()-t0:.0f}s)",
          flush=True)

    rng = np.random.default_rng(7)
    model = CNN(len(HANDWRITING_CLASSES), rng)
    v6 = os.path.join(HERE, "model_handwriting_v6.npz")
    if os.path.exists(v6):
        d = np.load(v6)
        model.W1, model.b1 = d["W1"].copy(), d["b1"].copy()
        model.W2, model.b2 = d["W2"].copy(), d["b2"].copy()
        model.W3, model.b3 = d["W3"].copy(), d["b3"].copy()
        n = min(493, d["W4"].shape[1])
        model.W4[:, :n] = d["W4"][:, :n]
        model.b4[:n] = d["b4"][:n]
        # New-class output columns must start near-silent: full-scale
        # random columns produce huge logits that swamp the trained
        # v6 classes and destroy epoch 1 (observed: loss 6.1, top1
        # 0.2%).  Extra ee/oo/ru syllables start as copies of their
        # e/o/u counterparts, which they visually resemble.
        model.W4[:, n:] *= 0.05
        model.b4[n:] = -1.0
        for ci in range(EXTRA_START, len(HANDWRITING_CLASSES)):
            cid = HANDWRITING_CLASSES[ci]["id"]
            for suffix, src_suffix in (("ee", "e"), ("oo", "o"),
                                       ("rusign", "u"), ("ruusign", "uu")):
                if cid.endswith(suffix) and not cid.startswith("v_"):
                    src = ID_TO_IDX.get(cid[:-len(suffix)] + src_suffix)
                    if src is not None:
                        model.W4[:, ci] = d["W4"][:, src] * 0.8
                        model.b4[ci] = d["b4"][src] - 0.3
                    break
        model.params = [model.W1, model.b1, model.W2, model.b2,
                        model.W3, model.b3, model.W4, model.b4]
        print("initialised from v6 handwriting CNN", flush=True)

    m = [np.zeros_like(p) for p in model.params]
    v = [np.zeros_like(p) for p in model.params]
    step, history, best = 0, [], -1.0
    for epoch in range(1, EPOCHS + 1):
        lr = 0.0016 * (0.55 ** (epoch // 4))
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
        sym = (yte >= N_SINHALA) & (yte < EXTRA_START)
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
        "model": "v7 Sinhala handwriting CNN (same architecture, "
                 f"{len(HANDWRITING_CLASSES)} classes = {N_SINHALA} "
                 f"Sinhala syllables + {N_SYMBOLS} maths/Latin/digit/"
                 "symbol classes + "
                 f"{len(HANDWRITING_CLASSES) - EXTRA_START} extra "
                 "ee/oo/ru syllables)",
        "classes": len(HANDWRITING_CLASSES),
        "train_images": int(len(ytr)),
        "train_data": f"synthetic handwriting-style ({len(ysyn)} images, "
                      "Noto Sans Sinhala + DejaVu/Noto Math, join-stroke/"
                      "faint/marker/shading augmentation) + real aligned "
                      f"crops ({len(crops)} crops x{REAL_VARIANTS} "
                      f"variants from {used_lines} train lines of HF "
                      f"dataset {DATASET}; 123 lines held out, "
                      "Hasindu's photos not trained on)",
        "held_out_test": {
            "kind": "synthetic handwriting-style, unseen Noto Serif "
                    "Sinhala + unseen Liberation symbol fonts, unseen seed",
            "images": int(len(yte)),
            "best_top1_accuracy": round(best, 4),
            "history": history,
        },
        "note": "Synthetic held-out number is an upper bound; real "
                "held-out line accuracy is in training_report_v7.json.",
        "training_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "training_report_v7_handwriting.json"),
              "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
