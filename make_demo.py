"""Make a fake stone inscription to test predict.py end to end.
Text:  devanapiya tisa maharaja / budha sarana
       දෙවනපිය තිස මහරජ / බුධ සරණ   (syllable spacing, as carved)"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from common import find_font

LINES = [
    ["\U00011024\U00011042", "\U0001102f", "\U00011026", "\U00011027\U0001103a",
     "\U0001102c", " ", "\U00011022\U0001103a", "\U00011032", " ",
     "\U0001102b", "\U00011033", "\U0001102d", "\U0001101a"],
    ["\U00011029\U0001103c", "\U00011025", " ", "\U00011032", "\U0001102d", "\U00011021"],
]


def main(out="demo_inscription.png"):
    rng = np.random.default_rng(3)
    W, H = 1500, 460
    # stone texture
    base = rng.normal(178, 16, (H, W))
    base = np.asarray(Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(2)), dtype=float)
    base += rng.normal(0, 7, (H, W))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(find_font(), 86)
    y = 70
    for line in LINES:
        x = 70
        for syl in line:
            if syl == " ":
                x += 55
                continue
            # carved look: light offset below, dark groove on top
            d.text((x + 2, y + 3), syl, font=font, fill=(215, 210, 198))
            d.text((x, y), syl, font=font, fill=(58, 52, 45))
            x += 96
        y += 190
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    img.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
