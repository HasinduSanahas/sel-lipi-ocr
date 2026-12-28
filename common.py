"""Shared rendering / preprocessing. Only needs numpy + Pillow."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

IMG = 24  # model input is IMG x IMG, glyph ink = 1.0, background = 0.0

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansBrahmi-Regular.ttf",
    "NotoSansBrahmi-Regular.ttf",
]


def find_font():
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "NotoSansBrahmi-Regular.ttf not found. Download it from Google Fonts "
        "(Noto Sans Brahmi) and put it next to these scripts."
    )


def render_glyph(brahmi_text, size=72):
    """Render one syllable, tightly cropped, as a grayscale PIL image (ink=black)."""
    font = ImageFont.truetype(find_font(), size)
    img = Image.new("L", (size * 2, size * 2), 255)
    d = ImageDraw.Draw(img)
    d.text((size // 2, size // 2), brahmi_text, font=font, fill=0, anchor="mm")
    bbox = img.point(lambda p: 255 if p < 128 else 0).getbbox()
    if bbox is None:
        raise ValueError(f"glyph did not render: {brahmi_text!r}")
    pad = 6
    bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
            min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad))
    return img.crop(bbox)


def _label_components(ink):
    """Connected-component labels for a boolean ink mask (8-connectivity)."""
    try:
        from scipy import ndimage
        labels, _ = ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
        return labels
    except Exception:
        pass
    h, w = ink.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for sy in range(h):
        for sx in range(w):
            if not ink[sy, sx] or labels[sy, sx]:
                continue
            current += 1
            stack = [(sy, sx)]
            labels[sy, sx] = current
            while stack:
                y, x = stack.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < h and 0 <= nx < w and ink[ny, nx]
                                and not labels[ny, nx]):
                            labels[ny, nx] = current
                            stack.append((ny, nx))
    return labels


def clean_speckles(gray_img):
    """Remove small ink specks (rock pits) that are not part of the glyph.

    Real estampage/photo crops contain many tiny pits; left in, they stretch
    the ink bounding box and shrink/shift the actual letter.  Components
    smaller than 6% of the largest stroke component are dropped.  The
    threshold is low enough to keep real diacritic dots (e.g. tha).
    """
    img = gray_img.convert("L")
    if max(img.size) > 128:
        s = 128 / max(img.size)
        img = img.resize((max(1, round(img.width * s)),
                          max(1, round(img.height * s))), Image.LANCZOS)
    ink = np.asarray(img) < 160
    if ink.sum() < 20:
        return img
    labels = _label_components(ink)
    counts = np.bincount(labels.ravel())
    if len(counts) <= 2:
        return img
    largest = counts[1:].max()
    keep = counts >= max(12, 0.06 * largest)
    keep[0] = False
    cleaned = keep[labels]
    if cleaned.sum() < 10:
        return img
    return Image.fromarray(np.where(cleaned, 0, 255).astype(np.uint8))


def normalize_crop(gray_img):
    """PIL grayscale crop (ink dark) -> float32 vector IMG*IMG, ink=1."""
    img = clean_speckles(gray_img)
    # trim to ink
    mask = img.point(lambda p: 255 if p < 160 else 0)
    bbox = mask.getbbox()
    if bbox:
        pad = 4
        bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad))
        img = img.crop(bbox)
    # fit into square keeping aspect ratio
    scale = (IMG - 6) / max(img.width, img.height)
    nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (IMG, IMG), 255)
    canvas.paste(img, ((IMG - nw) // 2, (IMG - nh) // 2))
    arr = (255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0
    return arr.reshape(-1)


def augment(gray_img, rng):
    """Stone-like damage: rotation, erosion/dilation, blur, speckle, cracks.

    v2 adds the look of real carved / estampage glyphs: thin scratched
    strokes, outline-only strokes, and broken strokes, which the bold
    font glyphs alone do not resemble.
    """
    img = gray_img.copy()
    # non-uniform scale: hand-carved glyphs vary a lot in aspect ratio
    if rng.random() < 0.85:
        img = img.resize((max(8, round(img.width * rng.uniform(0.82, 1.22))),
                          max(8, round(img.height * rng.uniform(0.88, 1.14)))),
                         Image.BILINEAR)
    r = rng.random()
    if r < 0.22:
        # thin scratched stroke: erode twice
        img = img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MaxFilter(3))
    elif r < 0.40:
        # outline only: ink minus eroded ink
        arr = np.asarray(img)
        ink = arr < 140
        eroded = ink.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded &= np.roll(np.roll(ink, dy, 0), dx, 1)
        outline = ink & ~eroded
        img = Image.fromarray(np.where(outline, 0, 255).astype(np.uint8))
    elif r < 0.58:
        img = img.filter(ImageFilter.MaxFilter(3))   # thinner / eroded strokes
    elif r < 0.72:
        img = img.filter(ImageFilter.MinFilter(3))   # thicker strokes
    # broken strokes: erase a random band
    if rng.random() < 0.30:
        arr = np.asarray(img).copy()
        if rng.random() < 0.5:
            y = rng.integers(0, arr.shape[0])
            arr[max(0, y - 2):y + 3, :] = 255
        else:
            x = rng.integers(0, arr.shape[1])
            arr[:, max(0, x - 2):x + 3] = 255
        img = Image.fromarray(arr)
    # rotation + slight shear via affine
    angle = rng.uniform(-9, 9)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255, expand=True)
    if rng.random() < 0.5:
        shear = rng.uniform(-0.12, 0.12)
        img = img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0),
                            resample=Image.BILINEAR, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32)
    # uneven lighting / low contrast
    contrast = rng.uniform(0.55, 1.0)
    arr = 255.0 - (255.0 - arr) * contrast
    # speckle noise (stone grain)
    noise = rng.normal(0, rng.uniform(4, 22), arr.shape)
    arr = arr + noise
    # random pitting: erase small blobs of ink
    if rng.random() < 0.6:
        for _ in range(rng.integers(1, 7)):
            cy, cx = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
            rad = rng.integers(1, 5)
            y0, y1 = max(0, cy - rad), min(arr.shape[0], cy + rad)
            x0, x1 = max(0, cx - rad), min(arr.shape[1], cx + rad)
            arr[y0:y1, x0:x1] = np.maximum(arr[y0:y1, x0:x1], rng.uniform(180, 255))
    # occasional scratch line
    if rng.random() < 0.18:
        pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(pil)
        x0, y0 = rng.integers(0, pil.width), rng.integers(0, pil.height)
        x1, y1 = rng.integers(0, pil.width), rng.integers(0, pil.height)
        d.line([x0, y0, x1, y1], fill=int(rng.uniform(90, 170)), width=1)
        arr = np.asarray(pil, dtype=np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    return img


def augment_real(gray_img, rng):
    """Mild augmentation for real labelled crops.

    Real strokes are already thin and noisy, so this avoids the heavy
    erosion/outline damage used for bold synthetic glyphs and mostly
    varies geometry, thickness slightly, contrast and grain.
    """
    img = clean_speckles(gray_img)
    img = img.resize((max(8, round(img.width * rng.uniform(0.80, 1.25))),
                      max(8, round(img.height * rng.uniform(0.88, 1.15)))),
                     Image.BILINEAR)
    r = rng.random()
    if r < 0.18:
        img = img.filter(ImageFilter.MaxFilter(3))    # thinner
    elif r < 0.42:
        img = img.filter(ImageFilter.MinFilter(3))    # thicker
    img = img.rotate(rng.uniform(-8, 8), resample=Image.BILINEAR,
                     fillcolor=255, expand=True)
    if rng.random() < 0.5:
        shear = rng.uniform(-0.14, 0.14)
        img = img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0),
                            resample=Image.BILINEAR, fillcolor=255)
    arr = np.asarray(img, dtype=np.float32)
    arr = 255.0 - (255.0 - arr) * rng.uniform(0.6, 1.0)
    arr = arr + rng.normal(0, rng.uniform(3, 16), arr.shape)
    if rng.random() < 0.45:  # pitting
        for _ in range(rng.integers(1, 6)):
            cy, cx = rng.integers(0, arr.shape[0]), rng.integers(0, arr.shape[1])
            rad = rng.integers(1, 4)
            arr[max(0, cy - rad):cy + rad, max(0, cx - rad):cx + rad] = 255
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return img
