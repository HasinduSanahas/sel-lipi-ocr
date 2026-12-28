"""Make a synthetic later-Sinhala demo inscription (held-out Serif font).

Syllables are placed one by one like carved letters (not typeset words),
on a noisy stone-like background.  Truth:
  devanapiya tisa maharaja / budha sarana lene
"""
import os

import numpy as np
from PIL import Image, ImageFilter

from labels_sinhala import SINHALA_CLASSES
from train_sinhala import render

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = [
    ["de", "va", "na", "pi", "ya", "ti", "sa", "ma", "ha", "ra", "ja"],
    ["bu", "dha", "sa", "ra", "nna", "le", "nne"],
]
ID = {c["id"]: c for c in SINHALA_CLASSES}


def main(font="NotoSerifSinhala-Regular.ttf",
         out="demo_sinhala.png", seed=3):
    rng = np.random.default_rng(seed)
    cell_w, cell_h, pad = 92, 110, 40
    width = pad * 2 + cell_w * max(len(l) for l in LINES)
    height = pad * 2 + cell_h * len(LINES)
    arr = rng.normal(205, 14, (height, width))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    for li, line in enumerate(LINES):
        for ci, sid in enumerate(line):
            glyph = render(ID[sid]["sinhala"], font, size=64)
            glyph = glyph.rotate(rng.uniform(-3, 3), resample=Image.BILINEAR,
                                 fillcolor=255, expand=True)
            x = pad + ci * cell_w + int(rng.uniform(-4, 4))
            y = pad + li * cell_h + int(rng.uniform(-4, 4))
            # paste as dark ink with soft edges
            ink = (255 - np.asarray(glyph, dtype=np.float32)) / 255.0
            region = np.asarray(img.crop(
                (x, y, x + glyph.width, y + glyph.height)),
                dtype=np.float32)
            blended = region * (1 - 0.85 * ink) + 60 * (0.85 * ink)
            img.paste(Image.fromarray(
                np.clip(blended, 0, 255).astype(np.uint8)), (x, y))
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    path = os.path.join(HERE, out)
    img.save(path)
    print(path, "truth:", " / ".join(
        "".join(ID[s]["roman"] for s in line) for line in LINES))


if __name__ == "__main__":
    main()
