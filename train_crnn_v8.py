"""Train v8 CRNN+CTC line readers (Early Brahmi + Sinhala handwriting).

v7 read lines by cutting them into syllable cells (DP reader).  v8 adds
a sequence model (crnn.py, pure NumPy) that reads a whole line image
and emits the syllable sequence directly with CTC -- no cuts, so joined
/cursive glyphs and extra/missing syllables are handled by the model
instead of by segmentation heuristics.

Data (held-out test data and Hasindu's photos are never trained on):
* Brahmi: synthetic lines rendered from Noto Sans Brahmi glyphs with
  stone damage; lines assembled from real aligned estampage crops
  (data/real, train inscriptions only); real single-band train
  inscription images (164 of 191 train inscriptions segment to one
  band) with augmentation.  Sequences sampled from train
  transliterations.  20 train inscriptions are held out as validation
  for checkpoint selection; the 47-inscription test set is untouched.
* Handwriting: the 500 real train lines from HF
  sarmisarmitha/sinhala-handwritten-ocr-623 (123 held out, as in v7)
  with augmentation, plus synthetic Sinhala/maths lines rendered from
  Noto Sans Sinhala + DejaVu symbols with elastic warp, cursive joins,
  faint ink and ruled lines.  50 real train lines are held out as
  validation for checkpoint selection.

Saves model_crnn_brahmi.npz / model_crnn_handwriting.npz and
training_report_v8_training.json.  Only numpy + Pillow needed.
"""
import csv
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import augment, augment_real, render_glyph
from crnn import CRNN, Adam, ctc_greedy_decode, ctc_loss_and_grad
from labels import CLASSES as BRAHMI_CLASSES
from labels_handwriting import HANDWRITING_CLASSES
from line_reader import choose_mask, line_bands
from train_handwriting import (SINHALA_TRAIN_FONTS, SYMBOL_TRAIN_FONTS,
                               render_symbol)
from train_handwriting_v7 import REAL_DIR, text_to_ids
from train_sinhala import elastic_warp, render as render_sinhala

HERE = os.path.dirname(os.path.abspath(__file__))
LINE_H = 32
MATH_TEMPLATES = [
    "V = 1/3 πr²h", "V = 4/3 πr³", "A = 4πr²",
    "A = πrl", "l = √(r²+h²)", "V = πr²h",
    "A = 2πrh + 2πr²", "∫ cos x dx", "y = sin θ + cos θ",
    "x² + y² = r²", "θ = 30°", "a² + b² = c²",
]
BRAHMI_ID = {c["id"]: i for i, c in enumerate(BRAHMI_CLASSES)}


def line_to_array(img, max_w=512):
    """Grayscale PIL line (ink dark) -> (32, W) float32 ink=1, W % 4 == 0."""
    img = img.convert("L")
    # trim blank borders
    bbox = img.point(lambda p: 255 if p < 200 else 0).getbbox()
    if bbox:
        pad = 4
        bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                min(img.width, bbox[2] + pad),
                min(img.height, bbox[3] + pad))
        img = img.crop(bbox)
    w = max(16, round(img.width * LINE_H / max(1, img.height)))
    w = min(w, max_w)
    w = max(16, (w + 7) // 8 * 8)
    img = img.resize((w, LINE_H), Image.LANCZOS)
    return (255.0 - np.asarray(img, np.float32)) / 255.0


def mask_line_array(mask, band, max_w=512):
    y0, y1 = band["y0"], band["y1"] + 1
    x0, x1 = band.get("x0", 0), band.get("x1", mask.shape[1] - 1) + 1
    pad = max(2, (y1 - y0) // 8)
    y0 = max(0, y0 - pad)
    y1 = min(mask.shape[0], y1 + pad)
    crop = mask[y0:y1, x0:x1]
    img = Image.fromarray(np.where(crop, 0, 255).astype(np.uint8))
    return line_to_array(img, max_w=max_w)


def _paste_line(glyphs, rng, bg=235, join_prob=0.0, ruled=False,
                faint=True):
    """glyphs: list of grayscale PIL images (ink dark). -> PIL line."""
    heights = [g.height for g in glyphs]
    line_h = int(max(heights) * rng.uniform(1.15, 1.45)) + 8
    widths = []
    x = int(rng.integers(2, 10))
    positions = []
    for g in glyphs:
        positions.append(x)
        gap = rng.uniform(-0.12, 0.35) * g.width
        if rng.random() < 0.15:
            gap += rng.uniform(0.3, 0.9) * g.width   # word-ish gap
        x += int(g.width + gap)
    width = x + int(rng.integers(2, 10))
    base = rng.uniform(200, 255) if bg is None else bg
    arr = np.full((line_h, width), base, np.float32)
    arr += rng.normal(0, rng.uniform(2, 14), arr.shape)
    if rng.random() < 0.4:                            # shading gradient
        grad = np.linspace(rng.uniform(-35, 0), rng.uniform(0, 35), width)
        arr += grad[None, :]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    for g, gx in zip(glyphs, positions):
        gy = int((line_h - g.height) / 2 + rng.normal(0, line_h * 0.04))
        img.paste(g, (gx, max(0, gy)),
                  mask=g.point(lambda p: 255 - p))
    if join_prob and rng.random() < join_prob:        # cursive joins
        d = ImageDraw.Draw(img)
        y = int(line_h * rng.uniform(0.45, 0.75))
        for gx, g in zip(positions[:-1], glyphs[:-1]):
            x0 = gx + g.width - 2
            x1 = x0 + int(rng.uniform(4, 14))
            d.line([x0, y + rng.normal(0, 3), x1, y + rng.normal(0, 3)],
                   fill=int(rng.uniform(40, 120)), width=2)
    if ruled or rng.random() < 0.25:                  # ruled line
        d = ImageDraw.Draw(img)
        y = int(line_h * rng.uniform(0.8, 0.98))
        d.line([0, y, width, y + rng.normal(0, 2)],
               fill=int(rng.uniform(120, 190)), width=1)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))
    contrast = rng.uniform(0.35, 1.0) if faint else rng.uniform(0.85, 1.0)
    arr = 255.0 - (255.0 - np.asarray(img, np.float32)) * contrast
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ------------------------------------------------------------- Brahmi data --
class BrahmiData:
    def __init__(self, seed=8):
        rng = np.random.default_rng(seed)
        aligned = json.load(open(os.path.join(
            HERE, "data", "aligned_inscriptions.json"), encoding="utf-8"))
        train = [a for a in aligned if a["split"] == "train"]
        order = rng.permutation(len(train))
        self.val = [train[i] for i in order[:20]]
        self.train = [train[i] for i in order[20:]]
        self.sequences = [[BRAHMI_ID[s] for s in a["syllables"]]
                          for a in self.train]
        # output subset: syllables that actually occur in train
        # inscriptions + standalone vowels + consonant+a forms.
        # 280-way CTC from scratch collapses to blank on this CPU
        # budget; ~110 classes is learnable and covers the test set
        # except 4 rare syllables (disclosed in the report).
        subset = {s for seq in self.sequences for s in seq}
        subset |= {i for i, c in enumerate(BRAHMI_CLASSES)
                   if c["id"].startswith("v_") or c["id"].endswith("a")}
        self.class_subset = sorted(subset)
        freq = np.zeros(len(BRAHMI_CLASSES))
        for seq in self.sequences:
            for s in seq:
                freq[s] += 1
        self.freq = (freq + 0.5) / (freq + 0.5).sum()
        # real crops by class (train inscriptions only: filenames are
        # <number>_<index>.png and numbers of test inscriptions excluded)
        test_numbers = {a["number"] for a in aligned
                        if a["split"] == "test"}
        self.real_crops = {}
        real_dir = os.path.join(HERE, "data", "real")
        for cls_id in os.listdir(real_dir):
            if cls_id not in BRAHMI_ID:
                continue
            paths = []
            for f in os.listdir(os.path.join(real_dir, cls_id)):
                if f.rsplit("_", 1)[0] not in test_numbers:
                    paths.append(os.path.join(real_dir, cls_id, f))
            if paths:
                self.real_crops[BRAHMI_ID[cls_id]] = paths
        # synthetic glyph variant cache
        self.glyph_cache = {}
        for i, cls in enumerate(BRAHMI_CLASSES):
            variants = []
            base = render_glyph(cls["brahmi"], size=64)
            for _ in range(5):
                variants.append(augment(base, rng))
            self.glyph_cache[i] = variants
        self.clean_glyphs = [render_glyph(c["brahmi"], size=64)
                             for c in BRAHMI_CLASSES]
        # real single-band inscription lines (train split only)
        self.real_lines = []
        for a in self.train:
            path = os.path.join(HERE, "data", "real_raw", a["image"])
            if not os.path.exists(path):
                continue
            img = Image.open(path).convert("L")
            _mode, mask = choose_mask(img)
            bands = line_bands(mask)
            if len(bands) == 1:
                self.real_lines.append(
                    (mask, bands[0],
                     [BRAHMI_ID[s] for s in a["syllables"]]))
        print(f"brahmi: train {len(self.train)} val {len(self.val)} "
              f"real single-band lines {len(self.real_lines)} "
              f"real crop classes {len(self.real_crops)}", flush=True)

    def _sequence(self, rng):
        if rng.random() < 0.75:
            seq = self.sequences[rng.integers(len(self.sequences))]
            if len(seq) > 8:
                start = rng.integers(0, len(seq) - 4)
                length = int(rng.integers(5, min(22, len(seq) - start) + 1))
                return list(seq[start:start + length])
            return list(seq)
        length = int(rng.integers(5, 20))
        return list(rng.choice(len(BRAHMI_CLASSES), size=length,
                               p=self.freq))

    def _glyph(self, cls_idx, rng, real_prob):
        if rng.random() < real_prob and cls_idx in self.real_crops:
            path = self.real_crops[cls_idx][
                rng.integers(len(self.real_crops[cls_idx]))]
            g = Image.open(path).convert("L")
            g = augment_real(g, rng)
        else:
            variants = self.glyph_cache[cls_idx]
            g = variants[rng.integers(len(variants))].copy()
            if rng.random() < 0.5:
                g = augment(g, rng)
        target_h = int(rng.uniform(24, 38))
        scale = target_h / max(1, g.height)
        return g.resize((max(6, round(g.width * scale)), target_h),
                        Image.LANCZOS)

    def sample(self, rng, phase=1.0):
        if phase < 0.35:
            # curriculum: clean synthetic lines first so CTC learns
            # alignment before stone damage / real-domain noise
            seq = self._sequence(rng)[:14]
            glyphs = []
            for s in seq:
                g = self.clean_glyphs[s]
                target_h = int(rng.uniform(26, 34))
                glyphs.append(g.resize(
                    (max(6, round(g.width * target_h / g.height)), target_h),
                    Image.LANCZOS))
            img = _paste_line(glyphs, rng, bg=252, join_prob=0.0,
                              faint=False)
            return line_to_array(img), seq
        r = rng.random()
        if r < 0.22 and self.real_lines:
            mask, band, seq = self.real_lines[
                rng.integers(len(self.real_lines))]
            arr = mask_line_array(mask, band)
            img = Image.fromarray(
                np.clip(255 - arr * 255, 0, 255).astype(np.uint8))
            img = img.resize((img.width * 3, img.height * 3),
                             Image.LANCZOS)
            if rng.random() < 0.7:
                img = augment_real(img, rng)
            return line_to_array(img), seq
        seq = self._sequence(rng)
        real_prob = 0.75 if r < 0.62 else 0.0
        glyphs = [self._glyph(s, rng, real_prob) for s in seq]
        img = _paste_line(glyphs, rng, join_prob=0.25)
        if rng.random() < 0.15:                       # light on dark
            img = Image.fromarray(255 - np.asarray(img))
            arr = np.asarray(img, np.float32) / 255.0
            return line_to_array(Image.fromarray(
                np.clip(255 - arr * 255, 0, 255).astype(np.uint8))), seq
        return line_to_array(img), seq

    def val_set(self):
        """Real held-out train inscriptions (whole, all bands)."""
        out = []
        for a in self.val:
            path = os.path.join(HERE, "data", "real_raw", a["image"])
            if os.path.exists(path):
                out.append((path, [BRAHMI_ID[s] for s in a["syllables"]]))
        return out


# --------------------------------------------------------- handwriting data --
class HandwritingData:
    def __init__(self, seed=9):
        rng = np.random.default_rng(seed)
        test = json.load(open(os.path.join(
            HERE, "real_handwriting_test.json"), encoding="utf-8"))
        test_images = {r["image"] for r in test}
        rows = list(csv.DictReader(open(
            os.path.join(REAL_DIR, "data.csv"), encoding="utf-8")))
        train_rows = [r for r in rows if r["image"] not in test_images]
        order = rng.permutation(len(train_rows))
        self.val_rows = [train_rows[i] for i in order[:50]]
        self.train_rows = [train_rows[i] for i in order[50:]]
        self.texts = [r["text"] for r in self.train_rows]
        self.words = [w for t in self.texts for w in t.split()
                      if len(w) > 1]
        # output subset: classes in real train texts + all symbols +
        # maths-template classes + consonant+a forms (706 -> ~340)
        subset = set()
        for t in self.texts:
            subset.update(text_to_ids(t))
        for t in MATH_TEMPLATES:
            subset.update(text_to_ids(t))
        subset |= {i for i, c in enumerate(HANDWRITING_CLASSES)
                   if c.get("symbol") or c["id"].endswith("a")}
        self.class_subset = sorted(subset)
        self.subset_sinhala = [i for i in self.class_subset
                               if not HANDWRITING_CLASSES[i].get("symbol")]
        # synthetic glyph cache for common classes
        self.glyph_cache = {}
        print(f"handwriting: train {len(self.train_rows)} "
              f"val {len(self.val_rows)} (123 test held out)", flush=True)

    def _glyph(self, cls_idx, rng, light=False):
        if cls_idx not in self.glyph_cache:
            cls = HANDWRITING_CLASSES[cls_idx]
            text = cls.get("render") or cls["sinhala"]
            variants = []
            for _ in range(4):
                try:
                    if cls.get("symbol"):
                        font = SYMBOL_TRAIN_FONTS[
                            rng.integers(len(SYMBOL_TRAIN_FONTS))]
                        g = render_symbol(text, font, size=64)
                    else:
                        font = SINHALA_TRAIN_FONTS[
                            rng.integers(len(SINHALA_TRAIN_FONTS))]
                        g = render_sinhala(text, font, size=64)
                except Exception:
                    g = Image.new("L", (32, 48), 255)
                variants.append(g)
            self.glyph_cache[cls_idx] = variants
        variants = self.glyph_cache[cls_idx]
        g = variants[rng.integers(len(variants))].copy()
        if not light:
            g = elastic_warp(g, rng)
            if rng.random() < 0.5:
                g = augment(g, rng)
        target_h = int(rng.uniform(24, 38))
        scale = target_h / max(1, g.height)
        return g.resize((max(5, round(g.width * scale)), target_h),
                        Image.LANCZOS)

    def _synthetic(self, rng, light=False):
        r = rng.random()
        if r < 0.55:                                  # Sinhala words
            words = [self.words[rng.integers(len(self.words))]
                     for _ in range(int(rng.integers(2, 6)))]
            seq = text_to_ids(" ".join(words))
        elif r < 0.8:                                 # maths formula
            seq = text_to_ids(MATH_TEMPLATES[rng.integers(
                len(MATH_TEMPLATES))])
        else:                                         # random syllables
            seq = [int(self.subset_sinhala[rng.integers(
                len(self.subset_sinhala))])
                for _ in range(int(rng.integers(6, 18)))]
        if not seq:
            seq = [0]
        glyphs = [self._glyph(int(s), rng, light=light) for s in seq]
        img = _paste_line(glyphs, rng, join_prob=0.0 if light else 0.55,
                          ruled=not light, faint=not light)
        if not light:
            img = elastic_warp(img, rng)
        return line_to_array(img, max_w=448), [int(s) for s in seq]

    def _real(self, rng):
        row = self.train_rows[rng.integers(len(self.train_rows))]
        img = Image.open(os.path.join(REAL_DIR, row["image"])).convert("L")
        if rng.random() < 0.8:
            img = elastic_warp(img, rng)
        if rng.random() < 0.5:
            img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.BILINEAR,
                             fillcolor=255, expand=True)
        if rng.random() < 0.4:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
        contrast = rng.uniform(0.35, 1.0)
        arr = 255.0 - (255.0 - np.asarray(img, np.float32)) * contrast
        if rng.random() < 0.3:                        # ruled line
            pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            d = ImageDraw.Draw(pil)
            y = int(pil.height * rng.uniform(0.82, 0.98))
            d.line([0, y, pil.width, y], fill=int(rng.uniform(120, 190)),
                   width=max(1, pil.height // 40))
            arr = np.asarray(pil, np.float32)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return line_to_array(img, max_w=448), text_to_ids(row["text"])

    def sample(self, rng, phase=1.0):
        if phase < 0.3:
            return self._synthetic(rng, light=True)
        if rng.random() < 0.62:
            return self._real(rng)
        return self._synthetic(rng)

    def val_set(self):
        return [(os.path.join(REAL_DIR, r["image"]), text_to_ids(r["text"]))
                for r in self.val_rows]


# ------------------------------------------------------------------ training --
def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y))
            prev = cur
    return dp[-1]


def ensure_width(arr, seq):
    """CTC needs at least one timestep per syllable (plus repeats)."""
    need = 8 * (len(seq) + sum(1 for a, b in zip(seq, seq[1:]) if a == b) + 2)
    if arr.shape[1] >= need:
        return arr
    img = Image.fromarray(np.clip(255 - arr * 255, 0, 255).astype(np.uint8))
    img = img.resize((need, LINE_H), Image.LANCZOS)
    return (255.0 - np.asarray(img, np.float32)) / 255.0


def make_batch(samples):
    width = max(s[0].shape[1] for s in samples)
    width = max(16, (width + 7) // 8 * 8)
    images = np.zeros((len(samples), LINE_H, width), np.float32)
    lengths = []
    for i, (arr, _seq) in enumerate(samples):
        images[i, :, :arr.shape[1]] = arr
        lengths.append(arr.shape[1] // 8)
    return images, [s[1] for s in samples], lengths


def train_model(name, data, n_classes, epochs, per_epoch, batch=16,
                lr=3.5e-3, seed=3, val_fn=None, init_cnn=None,
                class_subset=None):
    rng = np.random.default_rng(seed)
    if class_subset is not None:
        n_classes = len(class_subset)
    model = CRNN(n_classes, seed=seed)
    model.class_indices = class_subset
    remap = ({g: i for i, g in enumerate(class_subset)}
             if class_subset is not None else None)
    if init_cnn and os.path.exists(os.path.join(HERE, init_cnn)):
        # transfer v7 CNN stroke features (conv1 centre crop, conv2 exact)
        d = np.load(os.path.join(HERE, init_cnn))
        model.p["conv1_w"].data = d["W1"][:, :, 1:4, 1:4].copy() * 1.5
        model.p["conv1_b"].data = d["b1"].copy()
        model.p["conv2_w"].data = d["W2"].copy()
        model.p["conv2_b"].data = d["b2"].copy()
        print(name, "initialised conv1/conv2 from", init_cnn, flush=True)
    opt = Adam(model.params(), lr=lr)
    best = {"val_accuracy": -9e9}
    history = []
    for epoch in range(1, epochs + 1):
        if epoch == int(epochs * 0.6) + 1:
            opt.lr *= 0.4
        if epoch == int(epochs * 0.85) + 1:
            opt.lr *= 0.4
        t0 = time.time()
        phase = epoch / epochs
        samples = [(ensure_width(a, s), s) for a, s in
                   (data.sample(rng, phase) for _ in range(per_epoch))]
        samples.sort(key=lambda s: s[0].shape[1])
        batches = [samples[i:i + batch]
                   for i in range(0, len(samples), batch)]
        rng.shuffle(batches)
        total_loss = 0.0
        for chunk in batches:
            images, targets, lengths = make_batch(chunk)
            if remap is not None:
                targets = [[remap[t] for t in seq if t in remap]
                           for seq in targets]
            model.zero_grad()
            logits = model.forward(images)
            loss, dlogits = ctc_loss_and_grad(logits.data, targets, lengths)
            logits.grad = dlogits
            logits.backward()
            opt.step()
            total_loss += loss * len(chunk)
        entry = {"epoch": epoch,
                 "loss": round(total_loss / per_epoch, 4),
                 "seconds": round(time.time() - t0, 1)}
        if val_fn is not None and (epoch % 2 == 0 or epoch == epochs):
            acc = val_fn(model)
            entry["val_accuracy"] = round(acc, 4)
            if acc > best["val_accuracy"]:
                best = {"val_accuracy": acc, "epoch": epoch}
                model.save(os.path.join(HERE, f"model_crnn_{name}.npz"))
        history.append(entry)
        print(name, entry, flush=True)
    if val_fn is None:
        model.save(os.path.join(HERE, f"model_crnn_{name}.npz"))
        best = {"epoch": epochs}
    return best, history


def read_array(model, arr):
    width = max(16, (arr.shape[1] + 7) // 8 * 8)
    img = np.zeros((1, LINE_H, width), np.float32)
    img[0, :, :arr.shape[1]] = arr
    logits = model.forward(img).data[0, :arr.shape[1] // 8]
    ids, conf, confs = ctc_greedy_decode(logits)
    if getattr(model, "class_indices", None):
        ids = [model.class_indices[i] for i in ids]
    return ids, conf, confs


def brahmi_val_fn(data):
    val = data.val_set()

    def fn(model):
        total_edit = total = 0
        for path, truth in val:
            img = Image.open(path).convert("L")
            _mode, mask = choose_mask(img)
            pred = []
            for band in line_bands(mask):
                ids, _conf, _ = read_array(model, mask_line_array(mask, band))
                pred += ids
            total_edit += edit_distance(pred, truth)
            total += len(truth)
        return 1 - total_edit / max(1, total)

    return fn


def handwriting_val_fn(data):
    val = data.val_set()

    def fn(model):
        total_edit = total = 0
        for path, truth in val:
            img = Image.open(path).convert("L")
            ids, _conf, _ = read_array(model, line_to_array(img, max_w=448))
            total_edit += edit_distance(ids, truth)
            total += len(truth)
        return 1 - total_edit / max(1, total)

    return fn


def main():
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    report_path = os.path.join(HERE, "training_report_v8_training.json")
    report = {}
    if os.path.exists(report_path):
        report = json.load(open(report_path, encoding="utf-8"))
    if which in ("both", "brahmi"):
        data = BrahmiData()
        best, history = train_model(
            "brahmi", data, len(BRAHMI_CLASSES), epochs=48, per_epoch=768,
            batch=16, lr=3.5e-3, val_fn=brahmi_val_fn(data),
            init_cnn="model_cnn_v4.npz",
            class_subset=data.class_subset)
        report["brahmi"] = {"best": best, "history": history,
                            "train_inscriptions": len(data.train),
                            "val_inscriptions": len(data.val),
                            "real_single_band_lines": len(data.real_lines)}
    if which in ("both", "handwriting"):
        data = HandwritingData()
        best, history = train_model(
            "handwriting", data, len(HANDWRITING_CLASSES), epochs=40,
            per_epoch=768, batch=16, lr=3.5e-3,
            val_fn=handwriting_val_fn(data),
            init_cnn="model_handwriting.npz",
            class_subset=data.class_subset)
        report["handwriting"] = {"best": best, "history": history,
                                 "train_lines": len(data.train_rows),
                                 "val_lines": len(data.val_rows)}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("wrote", report_path)


if __name__ == "__main__":
    main()
