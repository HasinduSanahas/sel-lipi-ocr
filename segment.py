"""Segmentation for real inscriptions.

Three kinds of image show up in practice:
  1. estampage: white thin glyphs inside a black rock band on white paper
  2. photo, light letters on dark rock (e.g. Vellaveli)
  3. photo / tracing, dark letters on light stone

We build candidate ink masks for each polarity, suppress rock texture with
median + morphological cleanup, extract components, group strokes into
syllables, and score candidates by how letter-like the result is
(component count, size uniformity, line alignment, ink fraction).
predict.py picks the best-scoring candidate; collect/align code reuses it.
"""
import numpy as np
from PIL import Image, ImageFilter

try:  # optional speed-up; the pure-numpy/Pillow fallback below also works
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _ndimage = None


def components_labeled(mask):
    """Connected components (8-connectivity).

    Returns (boxes, label_image).  Boxes carry a 1-based ``label`` matching
    the label image; pixel lists are not stored (they made real rock photos
    very slow and memory-hungry).
    """
    mask = np.asarray(mask, dtype=bool)
    if _ndimage is not None:
        labels, n = _ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            return [], labels
        areas = np.bincount(labels.ravel(), minlength=n + 1)
        boxes = []
        for label, sl in enumerate(_ndimage.find_objects(labels), start=1):
            if sl is None:
                continue
            boxes.append({"x0": int(sl[1].start), "x1": int(sl[1].stop - 1),
                          "y0": int(sl[0].start), "y1": int(sl[0].stop - 1),
                          "area": int(areas[label]), "label": int(label),
                          "pts": []})
        return boxes, labels

    ys, xs = np.nonzero(mask)
    pts_set = set(zip(ys.tolist(), xs.tolist()))
    seen = set()
    boxes = []
    labels = np.zeros(mask.shape, dtype=np.int32)
    for start in pts_set:
        if start in seen:
            continue
        stack, pts = [start], []
        seen.add(start)
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (y + dy, x + dx)
                    if nb in pts_set and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        label = len(boxes) + 1
        for y, x in pts:
            labels[y, x] = label
        ys_p = [p[0] for p in pts]
        xs_p = [p[1] for p in pts]
        boxes.append({"x0": min(xs_p), "x1": max(xs_p),
                      "y0": min(ys_p), "y1": max(ys_p),
                      "area": len(pts), "label": label, "pts": []})
    return boxes, labels


def components(mask):
    return components_labeled(mask)[0]


def _local_mean(arr, win):
    pad = win // 2
    padded = np.pad(arr, pad, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = (integral[win:, win:] - integral[:-win, win:]
         - integral[win:, :-win] + integral[:-win, :-win])
    return s / (win * win)


def _clean(mask):
    """Remove isolated specks: keep pixels with >=2 ink neighbours."""
    m = mask.astype(np.int16)
    neigh = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neigh += np.roll(np.roll(m, dy, 0), dx, 1)
    return mask & (neigh >= 2)


def _opening(mask):
    er = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            er &= np.roll(np.roll(mask, dy, 0), dx, 1)
    di = er.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            di |= np.roll(np.roll(er, dy, 0), dx, 1)
    return di


def _remove_ruled_lines(mask):
    """Erase long thin horizontal runs (notebook ruling / whiteboard
    frame edges) while keeping letter strokes that cross them.

    A ruled line shows up as a row that is ink across most of the width
    for only a few consecutive rows.  Rows in such a thin, wide run are
    cleared; glyph strokes crossing the line lose a few pixels but stay
    recognisable, whereas leaving the line joins the whole text line
    (and often the next one) into a single component.
    """
    mask = mask.copy()
    if mask.size == 0:
        return mask
    row_frac = mask.mean(axis=1)
    wide = row_frac > 0.55
    y = 0
    h = mask.shape[0]
    while y < h:
        if wide[y]:
            y0 = y
            while y < h and wide[y]:
                y += 1
            if y - y0 <= max(3, h // 200):
                mask[y0:y] = False
        else:
            y += 1
    return mask


def candidate_masks(gray_img):
    """Yield (name, ink_mask) candidates. gray_img: PIL 'L'."""
    img = gray_img.convert("L")
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)), Image.LANCZOS)
    smooth = img.filter(ImageFilter.MedianFilter(3))
    arr = np.asarray(smooth, dtype=np.float32)
    win = max(25, (arr.shape[1] // 14) | 1)
    local = _local_mean(arr, win)

    # dark letters on light ground
    yield "dark-on-light", _clean(arr < local - 22)
    # light letters on dark ground (photo)
    yield "light-on-dark", _clean(arr > local + 22)
    # v5 rock-photo variants: faint carving needs a weaker threshold,
    # heavy rock texture a stronger one / heavier median smoothing.
    # The v5 router tries these and keeps whichever the script models
    # actually recognise; choose_mask alone may pick a worse one.
    yield "dark-weak", _clean(arr < local - 13)
    yield "light-weak", _clean(arr > local + 13)
    yield "dark-strong", _clean(arr < local - 34)
    yield "light-strong", _clean(arr > local + 34)
    smooth5 = np.asarray(img.filter(ImageFilter.MedianFilter(5)),
                         dtype=np.float32)
    local5 = _local_mean(smooth5, win)
    yield "dark-smooth", _clean(smooth5 < local5 - 18)
    yield "light-smooth", _clean(smooth5 > local5 + 18)
    # v7 handwriting variants.  Faint marker/pencil on a whiteboard or
    # washed-out pen on coloured paper can be only ~8 grey levels below
    # the local background, under every threshold above; a small-window
    # adaptive threshold follows paper shading/shadow gradients that the
    # large window averages away; and ruled notebook lines (long thin
    # horizontal runs) otherwise join every letter in a line into one
    # component and merge adjacent lines.  These are extra candidates:
    # predict.py's handwriting path tries every dark* mask and lets model
    # confidence decide, and choose_mask (Brahmi) ignores them, so sel
    # lipi behaviour is unchanged.
    yield "dark-faint", _clean(arr < local - 7)
    win_small = max(15, (arr.shape[1] // 40) | 1)
    local_small = _local_mean(arr, win_small)
    yield "dark-adaptive", _clean(arr < local_small - 10)
    yield "dark-ruled", _remove_ruled_lines(_clean(arr < local - 13))
    yield "dark-faint-ruled", _remove_ruled_lines(_clean(arr < local - 7))

    # estampage: black band, white glyph holes inside it.
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    dark = blurred < 150
    if dark.mean() > 0.03:
        bands = [b for b in components(dark) if b["area"] > 0.01 * arr.size]
        if bands:
            # white holes fully inside a band bbox, not touching image border
            white_boxes, white_labels = components_labeled(~dark)
            selected = []
            for b in white_boxes:
                if b["x0"] == 0 or b["y0"] == 0 or b["x1"] >= arr.shape[1] - 1 or b["y1"] >= arr.shape[0] - 1:
                    continue  # outer paper background
                inside = any(bb["x0"] - 5 <= b["x0"] and b["x1"] <= bb["x1"] + 5
                             and bb["y0"] - 5 <= b["y0"] and b["y1"] <= bb["y1"] + 5
                             for bb in bands)
                if inside:
                    selected.append(b["label"])
            if selected:
                keep = np.zeros(int(white_labels.max()) + 1, dtype=bool)
                keep[selected] = True
                ink = keep[white_labels]
            else:
                ink = np.zeros_like(dark)
            ink = _clean(ink)
            yield "estampage", ink
            yield "estampage-open", _opening(ink)


def _split_wide(boxes, mask):
    if mask is None:
        return boxes
    out = []
    stack = list(boxes)
    while stack:
        b = stack.pop()
        w = b["x1"] - b["x0"] + 1
        h = b["y1"] - b["y0"] + 1
        if w > 1.55 * h and w > 55:
            sub = mask[b["y0"]:b["y1"] + 1, b["x0"]:b["x1"] + 1]
            col = sub.sum(axis=0)
            lo, hi = int(w * 0.25), int(w * 0.75)
            valley = lo + int(np.argmin(col[lo:hi]))
            if col[valley] < 0.10 * h:
                for x0, x1 in [(b["x0"], b["x0"] + valley - 1),
                               (b["x0"] + valley + 1, b["x1"])]:
                    if x1 - x0 < 6:
                        continue
                    part = mask[b["y0"]:b["y1"] + 1, x0:x1 + 1]
                    ys, xs = np.nonzero(part)
                    if len(ys) < 20:
                        continue
                    stack.append({"x0": x0 + int(xs.min()), "x1": x0 + int(xs.max()),
                                  "y0": b["y0"] + int(ys.min()), "y1": b["y0"] + int(ys.max()),
                                  "area": int(len(ys)),
                                  "pts": [(b["y0"] + int(y), x0 + int(x)) for y, x in zip(ys, xs)]})
                continue
        out.append(b)
    return out


def group_syllables(boxes, mask=None):
    """Filter letter-like components, cluster into lines, merge strokes."""
    if not boxes:
        return [], 0
    if len(boxes) > 80:
        # rock pits are numerous and tiny; glyph strokes are area outliers
        med_area = float(np.median([b["area"] for b in boxes]))
        boxes = [b for b in boxes if b["area"] >= max(30, 12 * med_area)]
        if not boxes:
            return [], 0
    heights = np.array([b["y1"] - b["y0"] + 1 for b in boxes], dtype=float)
    # glyph height guess: 75th percentile of components taller than specks
    tall = heights[heights >= 8]
    if len(tall) == 0:
        return [], 0
    med_h = float(np.percentile(tall, 75))
    boxes = _split_wide(boxes, mask)
    keep = []
    for b in boxes:
        w = b["x1"] - b["x0"] + 1
        h = b["y1"] - b["y0"] + 1
        if b["area"] < max(8, 0.01 * med_h * med_h):
            continue                      # pit / grain
        if h > 2.6 * med_h or w > 2.6 * med_h:
            continue                      # crack / band edge / blob
        if w > 4 * h and h < 0.35 * med_h:
            continue                      # long scratch
        keep.append(dict(b))
    if not keep:
        return [], med_h
    # lines by vertical centre
    keep.sort(key=lambda b: (b["y0"] + b["y1"]) / 2)
    lines = []
    for b in keep:
        cy = (b["y0"] + b["y1"]) / 2
        for line in lines:
            if abs(cy - line["cy"]) < 0.62 * med_h:
                line["boxes"].append(b)
                line["cy"] = float(np.mean([(x["y0"] + x["y1"]) / 2 for x in line["boxes"]]))
                break
        else:
            lines.append({"cy": cy, "boxes": [b]})
    lines.sort(key=lambda l: l["cy"])
    result = []
    for line in lines:
        bs = sorted(line["boxes"], key=lambda b: b["x0"])
        merged = []
        for b in bs:
            if merged:
                prev = merged[-1]
                gap = b["x0"] - prev["x1"]
                overlap = prev["x1"] - b["x0"] + 1
                min_w = min(prev["x1"] - prev["x0"] + 1, b["x1"] - b["x0"] + 1)
                if overlap > 0.35 * min_w or gap < 0.06 * med_h:
                    prev["x0"] = min(prev["x0"], b["x0"])
                    prev["x1"] = max(prev["x1"], b["x1"])
                    prev["y0"] = min(prev["y0"], b["y0"])
                    prev["y1"] = max(prev["y1"], b["y1"])
                    prev["area"] += b["area"]
                    prev["pts"] = prev.get("pts", []) + b.get("pts", [])
                    continue
            merged.append(dict(b))
        # drop lines that are probably texture: many tiny boxes, no tall glyph
        if len(merged) >= 2 or (merged and merged[0]["y1"] - merged[0]["y0"] > 0.6 * med_h):
            result.append(merged)
    return result, med_h


def score_candidate(mask, lines, med_h):
    """Higher = more letter-like. Used to choose polarity/mode."""
    boxes = [b for line in lines for b in line]
    if not boxes or med_h == 0:
        return -1e9
    ink_frac = float(mask.mean())
    if ink_frac > 0.35 or ink_frac < 0.001:
        return -1e9
    heights = np.array([b["y1"] - b["y0"] + 1 for b in boxes], dtype=float)
    widths = np.array([b["x1"] - b["x0"] + 1 for b in boxes], dtype=float)
    cv = heights.std() / (heights.mean() + 1e-6)
    score = 0.0
    score += min(len(boxes), 50) * 0.8
    score -= max(0, len(boxes) - 70) * 2.0
    score -= cv * 30
    score -= abs(np.log((widths.mean() + 1) / (heights.mean() + 1))) * 12
    score += sum(len(l) for l in lines if len(l) >= 4) * 1.2
    # glyph height relative to image: close-up inscriptions are big
    rel_h = med_h / mask.shape[0]
    if rel_h < 0.045:
        score -= (0.045 - rel_h) * 900
    elif rel_h > 0.45:
        score -= (rel_h - 0.45) * 120
    # ink fraction: letter strokes are a small part of the frame
    if ink_frac > 0.14:
        score -= (ink_frac - 0.14) * 350
    elif ink_frac < 0.006:
        score -= (0.006 - ink_frac) * 4000
    # many scattered lines usually means rock texture, not text
    if len(lines) > 6:
        score -= (len(lines) - 6) * 7
    # within a line, glyph tops/bottoms should roughly align
    for line in lines:
        if len(line) >= 4:
            tops = np.array([b["y0"] for b in line], dtype=float)
            score -= min(12.0, tops.std() / med_h * 10)
    return score


def segment_candidates(gray_img):
    """All candidate segmentations, best first.

    Each item is (score, mode_name, ink_mask, lines_of_boxes, med_h).
    Alignment code that knows the expected syllable count can search this
    list instead of relying only on the single best-scoring candidate.
    """
    img = gray_img.convert("L")
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)), Image.LANCZOS)
    out = []
    for name, mask in candidate_masks(img):
        lines, med_h = group_syllables(components(mask), mask)
        out.append((score_candidate(mask, lines, med_h), name, mask, lines, med_h))
    out.sort(key=lambda item: item[0], reverse=True)
    return out


def segment(gray_img):
    """Return (mode_name, ink_mask, lines_of_boxes, med_h) best candidate."""
    _, name, mask, lines, med_h = segment_candidates(gray_img)[0]
    return name, mask, lines, med_h


def guided_segment(gray_img, n_syllables):
    """Split a single-line estampage into exactly ``n_syllables`` cells.

    Used only for training-data alignment, where the transliteration tells
    us how many syllables there are.  Connected components often merge or
    split real glyphs, so instead we partition the ink band left-to-right
    with dynamic programming: boundaries prefer low-ink columns (valleys
    between letters), cell widths stay near the mean advance, and every
    cell must contain a plausible amount of ink.

    Returns (mode, mask, boxes, quality) or None.  Quality is a rough
    0..1 score; callers should still reject low-quality alignments.
    """
    if n_syllables < 4:
        return None
    img = gray_img.convert("L")
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)), Image.LANCZOS)
    masks = {name: mask for name, mask in candidate_masks(img)}
    mask = masks.get("estampage")
    if mask is None or mask.sum() < 200:
        return None

    col_ink = mask.sum(axis=0).astype(float)
    # smooth a little so one-pixel valleys in a stroke do not win
    kernel = np.ones(5) / 5
    col_smooth = np.convolve(col_ink, kernel, mode="same")
    total = col_ink.sum()
    cumulative = np.cumsum(col_ink)
    x0 = int(np.searchsorted(cumulative, 0.004 * total))
    x1 = int(np.searchsorted(cumulative, 0.996 * total))
    width = x1 - x0 + 1
    advance = width / n_syllables
    if advance < 14 or advance > 190:
        return None

    # Glyph height estimate: heights of the large (letter-stroke) components.
    # The median component is usually a rock pit, so weight by area instead.
    comps = components(mask)
    if comps:
        areas = np.array([b["area"] for b in comps], dtype=float)
        cutoff = max(40.0, 8.0 * float(np.median(areas)))
        big = [b for b in comps if b["area"] >= cutoff]
        if len(big) < 4:
            big = sorted(comps, key=lambda b: -b["area"])[:12]
        med_h = float(np.median([b["y1"] - b["y0"] + 1 for b in big]))
    else:
        med_h = advance * 1.3
    if not med_h or med_h < 12:
        rows = np.nonzero(mask.any(axis=1))[0]
        med_h = float(rows[-1] - rows[0] + 1) if len(rows) else advance * 1.3
    med_h = float(np.clip(med_h, advance * 0.85, advance * 2.0))

    # DP over boundary positions (step 2 px), boundaries near i*advance.
    step = 2
    positions = list(range(x0, x1 + 2, step))
    if positions[-1] != x1 + 1:
        positions.append(x1 + 1)
    pos_index = {p: i for i, p in enumerate(positions)}
    prefix = np.concatenate([[0], np.cumsum(col_ink)])
    mean_cell_ink = total / n_syllables
    INF = float("inf")
    # dp[k][j] = best cost for k cells ending at positions[j]
    dp = [[INF] * len(positions) for _ in range(n_syllables + 1)]
    parent = [[-1] * len(positions) for _ in range(n_syllables + 1)]
    dp[0][pos_index[x0]] = 0.0
    for k in range(1, n_syllables + 1):
        ideal_end = x0 + k * advance
        for j, end in enumerate(positions):
            if abs(end - ideal_end) > 0.48 * advance and k < n_syllables:
                continue
            if k == n_syllables and end != x1 + 1:
                continue
            best, best_i = INF, -1
            for i, start in enumerate(positions[:j]):
                if dp[k - 1][i] == INF:
                    continue
                cell_w = end - start
                if cell_w < 0.5 * advance or cell_w > 1.55 * advance:
                    continue
                cell_ink = prefix[end] - prefix[start]
                if cell_ink < 0.12 * mean_cell_ink:
                    continue
                cost = dp[k - 1][i]
                cost += 5.0 * ((cell_w - advance) / advance) ** 2
                cost += 1.2 * ((cell_ink - mean_cell_ink) / mean_cell_ink) ** 2
                if k < n_syllables:
                    # boundary should fall in a valley, not through a stroke
                    density = col_smooth[min(end, len(col_smooth) - 1)] / max(med_h, 1)
                    cost += 2.5 * min(density, 1.0)
                if cost < best:
                    best, best_i = cost, i
            dp[k][j] = best
            parent[k][j] = best_i
    end_j = pos_index[x1 + 1]
    if dp[n_syllables][end_j] == INF:
        return None
    bounds = [x1 + 1]
    j = end_j
    for k in range(n_syllables, 0, -1):
        j = parent[k][j]
        if j < 0:
            return None
        bounds.append(positions[j])
    bounds.reverse()

    boxes = []
    boundary_density = []
    for i in range(n_syllables):
        bx0, bx1 = bounds[i], bounds[i + 1] - 1
        cell = mask[:, bx0:bx1 + 1]
        ys, _ = np.nonzero(cell)
        if len(ys) == 0:
            return None
        # local vertical centre (the band often curves), robust to pits
        y_center = float(np.median(ys))
        half = med_h * 0.62
        by0 = int(max(0, round(y_center - half)))
        by1 = int(min(mask.shape[0] - 1, round(y_center + half)))
        boxes.append({"x0": int(bx0), "x1": int(bx1), "y0": by0, "y1": by1,
                      "area": int(cell.sum()), "label": 0, "pts": []})
        if i:
            boundary_density.append(
                col_smooth[min(bx0, len(col_smooth) - 1)] / max(med_h, 1))
    widths = np.array([b["x1"] - b["x0"] + 1 for b in boxes], dtype=float)
    inks = np.array([b["area"] for b in boxes], dtype=float)
    quality = 1.0
    quality -= min(0.45, float(widths.std() / widths.mean()) * 0.8)
    quality -= min(0.35, float(np.mean(boundary_density)) * 0.7) if boundary_density else 0
    quality -= min(0.25, float(inks.std() / inks.mean()) * 0.25)
    return "estampage-guided", mask, boxes, float(max(0.0, quality))
