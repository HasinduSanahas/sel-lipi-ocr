"""Synthetic handwritten demo note (held-out Serif + Liberation fonts).

Each token is rendered separately with position/size jitter, then the
whole note is slanted and put on a paper-like background, so it looks
more like pen writing than print.  Serif Sinhala and Liberation symbol
fonts were not used in handwriting training.
"""
import os

import numpy as np
from PIL import Image, ImageFilter

from labels_handwriting import HANDWRITING_CLASSES
from train_handwriting import render_symbol
from train_sinhala import render

HERE = os.path.dirname(os.path.abspath(__file__))
# tokens: Sinhala syllable display strings, or symbol ids
LINES = [
    ["කෙ", "තු", "ව", "ක", "ප", "රි", "මා", "ව",
     "sym_arrow", "digit_1", "sym_slash", "digit_3", "sym_pi",
     "lat_r", "sym_sup2", "lat_h"],
    ["සි", "ලි", "න්", "ඩ", "ර", "ය", "ප", "රි", "මා", "ව",
     "sym_arrow", "sym_pi", "lat_r", "sym_sup2", "lat_h"],
]
BY_SINHALA = {}
for c in HANDWRITING_CLASSES:
    BY_SINHALA.setdefault(c["sinhala"], c["id"])
BY_ID = {c["id"]: c for c in HANDWRITING_CLASSES}


def truth_ids():
    out = []
    for line in LINES:
        for tok in line:
            out.append(tok if tok in BY_ID else BY_SINHALA[tok])
    return out


def make(path=None, seed=42):
    rng = np.random.default_rng(seed)
    path = path or os.path.join(HERE, "demo_handwriting.png")
    canvas = Image.new("L", (1500, 420), 242)
    y = 60
    for line in LINES:
        x = 60
        for tok in line:
            if tok in BY_ID and BY_ID[tok].get("symbol"):
                img = render_symbol(
                    BY_ID[tok]["render"],
                    "/usr/share/fonts/truetype/liberation/"
                    "LiberationSerif-Italic.ttf", size=64)
            else:
                img = render(tok, "NotoSerifSinhala-Regular.ttf", size=64)
            scale = rng.uniform(0.85, 1.1)
            img = img.resize((max(8, round(img.width * scale)),
                              max(8, round(img.height * scale))),
                             Image.BILINEAR)
            # ink not pure black
            arr = np.asarray(img).astype(np.float32)
            arr = 255 - (255 - arr) * rng.uniform(0.65, 0.95)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            canvas.paste(img, (x, y + int(rng.integers(-6, 7))),
                         mask=img.point(lambda p: 255 - p))
            x += img.width + int(rng.integers(6, 18))
        y += 170
    canvas = canvas.transform(canvas.size, Image.AFFINE,
                              (1, -0.06, 30, 0, 1, 0),
                              resample=Image.BILINEAR, fillcolor=242)
    arr = np.asarray(canvas).astype(np.float32)
    arr += rng.normal(0, 5, arr.shape)
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    canvas = canvas.filter(ImageFilter.GaussianBlur(0.7))
    canvas.save(path)
    return path


if __name__ == "__main__":
    print(make())
    print(truth_ids())
