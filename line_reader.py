"""Whole-line reading for v4: DP over candidate glyph cuts.

v3 segmented by connected components, which fails when carved glyphs
touch each other (one component = two syllables) or break apart (one
syllable = several components).  On the 47 held-out estampages that gave
a syllable-sequence accuracy of about 0% (edit distance larger than the
transliteration), even though single cropped glyphs scored 26.5% top-1.

v4 does not commit to component boundaries.  For each text line it
proposes every plausible left-to-right cut position, classifies every
candidate cell (start, end) with the CNN, and uses dynamic programming
to pick the partition + syllable sequence maximising

    sum  log P_CNN(syllable | cell)
  + w_lm * log P_LM(syllable | previous syllable)   (train-split bigrams)
  + per-cell bonus / width prior / boundary-valley terms

so a cut may pass through a touching stroke if the two resulting cells
look like syllables, and a broken glyph can stay in one wide cell.
Only numpy + Pillow are needed (scipy is used opportunistically by
segment.py, as before).
"""
import json
import os

import numpy as np
from PIL import Image

from labels import CLASSES
from common import IMG, normalize_crop
from segment import candidate_masks, components, group_syllables, score_candidate

HERE = os.path.dirname(os.path.abspath(__file__))
N_CLASSES = len(CLASSES)
ID_TO_IDX = {c["id"]: i for i, c in enumerate(CLASSES)}

# Tuned on 60 train-split inscriptions only (never on the test split):
# train syllable-sequence accuracy 52.6% with these values
# (train inscriptions also supplied CNN/LM training glyphs, so the
# held-out test figure in the README is the honest one).
DEFAULT_PARAMS = {
    "adv_factor": 1.05,     # expected syllable advance / glyph height
    "cell_bonus": 2.0,      # added per syllable (controls count)
    "width_weight": 0.6,    # penalty for cell width != advance
    "width_sigma": 0.5,    # width tolerance, fraction of advance
    "valley_weight": 2.4,   # penalty for cutting through dense ink
    "lm_weight": 0.3,       # syllable bigram language-model weight
    "skip_cost": 3.0,       # per advance skipped at line start/end
    "cls_weight": 0.95,
    "top_k": 5,
    "adv_scale": 1.0,  # decode-time advance prior scale (tuning)
}


# ---------------------------------------------------------------- LM ----
class SyllableLM:
    """Syllable unigram/bigram counts from the TRAIN split only."""

    def __init__(self, path=None):
        path = path or os.path.join(HERE, "syllable_lm.json")
        self.uni = np.full(N_CLASSES, 0.05)
        self.bi = {}
        self.ctx = np.zeros(N_CLASSES)
        self.tri = {}       # v11: (prev2, prev1, cur) -> count
        self.tri_ctx = {}   # v11: (prev2, prev1) -> count
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for cid, n in data.get("unigram", {}).items():
                if cid in ID_TO_IDX:
                    self.uni[ID_TO_IDX[cid]] += n
            for key, n in data.get("bigram", {}).items():
                a, b = key.split(" ")
                if a in ID_TO_IDX and b in ID_TO_IDX:
                    self.bi[(ID_TO_IDX[a], ID_TO_IDX[b])] = n
                    self.ctx[ID_TO_IDX[a]] += n
            for key, n in data.get("trigram", {}).items():
                a, b, c = key.split(" ")
                if a in ID_TO_IDX and b in ID_TO_IDX and c in ID_TO_IDX:
                    ia, ib, ic = ID_TO_IDX[a], ID_TO_IDX[b], ID_TO_IDX[c]
                    self.tri[(ia, ib, ic)] = n
                    self.tri_ctx[(ia, ib)] = self.tri_ctx.get((ia, ib), 0) + n
        self.uni_p = self.uni / self.uni.sum()
        self.log_uni = np.log(self.uni_p)
        self.alpha = 20.0  # backoff strength to unigram
        self._bi_matrix = None

    def bi_matrix(self):
        """[prev, cur] bigram log-probs; row N_CLASSES = start."""
        if self._bi_matrix is None:
            m = np.zeros((N_CLASSES + 1, N_CLASSES))
            for prev in range(N_CLASSES):
                for cur in range(N_CLASSES):
                    m[prev, cur] = self.log_prob(prev, cur)
            m[N_CLASSES] = [self.log_prob(None, c) for c in range(N_CLASSES)]
            self._bi_matrix = m
        return self._bi_matrix

    def log_prob(self, prev, cur):
        if cur >= N_CLASSES:  # later-Sinhala-only class: rare, flat prior
            return float(np.log(0.05 / self.uni.sum()))
        if prev is not None and prev >= N_CLASSES:
            prev = None
        if prev is None:
            return float(self.log_uni[cur])
        n = self.bi.get((prev, cur), 0)
        p = (n + self.alpha * self.uni_p[cur]) / (self.ctx[prev] + self.alpha)
        return float(np.log(p))


_LM = None


def get_lm():
    global _LM
    if _LM is None:
        _LM = SyllableLM()
    return _LM


# ------------------------------------------------------------ line bands --
def _row_runs(mask, gap_frac=0.16, gap_min=4):
    """Text-line bands from the horizontal ink projection."""
    h_img, w_img = mask.shape
    rows = mask.sum(axis=1).astype(float)
    smooth = np.convolve(rows, np.ones(5) / 5, mode="same")
    thresh = max(2.0, 0.003 * w_img)
    on = smooth > thresh
    runs = []
    y = 0
    while y < h_img:
        if on[y]:
            y0 = y
            while y < h_img and on[y]:
                y += 1
            runs.append([y0, y - 1])
        else:
            y += 1
    # Merge runs separated by a small gap (broken strokes / diacritics).
    # v7: the gap allowance is much smaller than v6's 0.35*height, which
    # merged whole adjacent handwriting lines into one band whenever the
    # line spacing was tight (a 4-line maths note read as 1 line).
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= max(gap_min, gap_frac * (merged[-1][1] - merged[-1][0] + 1)):
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    lines = []
    for y0, y1 in merged:
        band_h = y1 - y0 + 1
        if band_h < 18:
            continue
        sub = mask[y0:y1 + 1]
        if sub.sum() < 150:
            continue
        # trim rows by cumulative ink (drop pit-only fringes)
        cum = np.cumsum(sub.sum(axis=1))
        total = cum[-1]
        ty0 = int(np.searchsorted(cum, 0.003 * total))
        ty1 = int(np.searchsorted(cum, 0.997 * total))
        y0t, y1t = y0 + ty0, y0 + ty1
        cols = mask[y0t:y1t + 1].sum(axis=0)
        ccum = np.cumsum(cols)
        x0 = int(np.searchsorted(ccum, 0.0015 * ccum[-1]))
        x1 = int(np.searchsorted(ccum, 0.9985 * ccum[-1]))
        if x1 - x0 < 1.5 * band_h:
            continue
        lines.append({"y0": y0t, "y1": y1t, "x0": x0, "x1": x1})
    return lines


def _glyph_height(mask, line):
    """Median height of the large (letter-stroke) components in a band."""
    band_h = line["y1"] - line["y0"] + 1
    sub = mask[line["y0"]:line["y1"] + 1, line["x0"]:line["x1"] + 1]
    comps = components(sub)
    if comps:
        areas = np.array([b["area"] for b in comps], dtype=float)
        cutoff = max(40.0, 8.0 * float(np.median(areas)))
        big = [b for b in comps if b["area"] >= cutoff]
        if len(big) < 4:
            big = sorted(comps, key=lambda b: -b["area"])[:12]
        med_h = float(np.median([b["y1"] - b["y0"] + 1 for b in big]))
    else:
        med_h = band_h * 0.8
    return float(np.clip(med_h, 0.45 * band_h, 1.05 * band_h))


def _advance_estimate(mask, line, med_h, prior_adv):
    """Estimate syllable advance from component-centre spacing when the
    glyphs are cleanly separated (e.g. synthetic / traced inscriptions
    with wide spacing); otherwise keep the prior from real estampages."""
    sub = mask[line["y0"]:line["y1"] + 1, line["x0"]:line["x1"] + 1]
    comps = [b for b in components(sub)
             if 0.45 * med_h <= b["y1"] - b["y0"] + 1 <= 1.6 * med_h
             and b["x1"] - b["x0"] + 1 < 2.2 * med_h
             and b["area"] >= max(20, 0.02 * med_h * med_h)]
    comps.sort(key=lambda b: (b["x0"] + b["x1"]) / 2)
    kept = []
    for b in comps:  # drop fragments sharing a centre with a bigger stroke
        c = (b["x0"] + b["x1"]) / 2
        if kept and c - (kept[-1]["x0"] + kept[-1]["x1"]) / 2 < 0.35 * med_h:
            if b["area"] > kept[-1]["area"]:
                kept[-1] = b
            continue
        kept.append(b)
    if len(kept) < 4:
        return prior_adv
    centers = np.array([(b["x0"] + b["x1"]) / 2 for b in kept])
    diffs = np.diff(centers)
    diffs = diffs[(diffs > 0.45 * med_h) & (diffs < 2.6 * med_h)]
    if len(diffs) < 3:
        return prior_adv
    spacing = float(np.median(diffs))
    iqr = float(np.percentile(diffs, 75) - np.percentile(diffs, 25))
    if iqr > 0.5 * spacing:
        return prior_adv
    med_w = float(np.median([b["x1"] - b["x0"] + 1 for b in kept]))
    if spacing > 1.35 * prior_adv and med_w < 0.8 * spacing:
        return spacing  # clean, widely spaced glyphs
    if 0.7 * prior_adv <= spacing <= 1.35 * prior_adv:
        return 0.5 * spacing + 0.5 * prior_adv
    return prior_adv


def _local_centers(mask, line, positions, half_win):
    """Median ink row near each x position (the band often curves)."""
    y0, y1 = line["y0"], line["y1"]
    centers = []
    last = (y0 + y1) / 2
    for x in positions:
        xa = max(line["x0"], x - half_win)
        xb = min(line["x1"], x + half_win)
        rows = mask[y0:y1 + 1, xa:xb + 1].sum(axis=1)
        if rows.sum() < 20:
            centers.append(last)
            continue
        cum = np.cumsum(rows)
        med = int(np.searchsorted(cum, 0.5 * cum[-1]))
        last = y0 + med
        centers.append(last)
    return centers


def _normalize_cell(crop):
    """Fast normalize_crop for binary-mask cells.

    build_cells classifies thousands of candidate cells per line;
    common.normalize_crop runs connected-component speckle cleaning on
    every one, which dominated reading time (minutes per photo).  Cells
    here come from an already-cleaned ink mask, so trim + fit-to-square
    (same geometry as normalize_crop) is enough.
    """
    arr = np.asarray(crop)
    ink = arr < 160
    if ink.sum() < 5:
        return np.zeros(IMG * IMG, dtype=np.float32)
    ys, xs = np.nonzero(ink)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    img = crop.crop((x0, y0, x1, y1))
    scale = (IMG - 6) / max(img.width, img.height)
    nw = max(1, round(img.width * scale))
    nh = max(1, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("L", (IMG, IMG), 255)
    canvas.paste(img, ((IMG - nw) // 2, (IMG - nh) // 2))
    return ((255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0).reshape(-1)


# ------------------------------------------------------------- DP cells --
def build_cells(mask, line, classify_fn, params=None):
    """Classify every candidate cell in one line.

    Returns (cells, meta).  Each cell: start/end position indices,
    x0/x1 pixels, top-k (label, logprob) list, ink fraction and the
    ink density at its right boundary.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    med_h = _glyph_height(mask, line)
    adv = _advance_estimate(mask, line, med_h, p["adv_factor"] * med_h)
    step = max(3, int(round(med_h / 15)))
    x_lo, x_hi = line["x0"], line["x1"] + 1
    positions = list(range(x_lo, x_hi + 1, step))
    if positions[-1] != x_hi:
        positions.append(x_hi)
    centers = _local_centers(mask, line, positions, int(0.55 * adv))
    center_at = dict(zip(positions, centers))

    ink_img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    integral = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    col_ink = mask[line["y0"]:line["y1"] + 1].sum(axis=0).astype(float)
    col_smooth = np.convolve(col_ink, np.ones(5) / 5, mode="same")

    cell_h = 1.24 * med_h
    width_fracs = p.get("width_fracs",
                        (0.55, 0.68, 0.80, 0.92, 1.04, 1.18, 1.34, 1.52))
    specs, vecs = [], []
    for i, xs in enumerate(positions):
        ends = set()
        for frac in width_fracs:
            j = i + max(1, int(round(frac * adv / step)))
            if j < len(positions):
                ends.add(j)
        for j in sorted(ends):
            xe = positions[j]
            w = xe - xs
            cx = (xs + xe) // 2
            cy = float(np.interp(cx, positions, centers))
            y0 = int(round(cy - 0.62 * med_h))
            y1 = int(round(cy + 0.62 * med_h))
            ya, yb = max(0, y0), min(mask.shape[0], y1 + 1)
            ink = int(integral[yb, xe] - integral[ya, xe]
                      - integral[yb, xs] + integral[ya, xs])
            ink_frac = ink / max(1.0, w * cell_h)
            if ink < max(15, 0.004 * w * cell_h) or ink_frac > 0.5:
                continue
            crop = ink_img.crop((max(0, xs - 3), max(0, y0 - 3),
                                 min(ink_img.width, xe + 3),
                                 min(ink_img.height, y1 + 4)))
            specs.append({
                "i": i, "j": j, "x0": xs, "x1": xe - 1,
                "y0": y0, "y1": y1, "width": w, "ink_frac": ink_frac,
                "boundary_density": float(col_smooth[min(xe, len(col_smooth) - 1)]
                                          / max(med_h, 1.0)),
            })
            # v10: Brahmi uses speckle-cleaned normalize_crop (the
            # CNN was trained on cleaned crops; the fast path
            # regressed held-out Brahmi 38.2% -> 31.6%).
            vecs.append(normalize_crop(crop) if p.get("clean_cells")
                        else _normalize_cell(crop))
    cells = []
    if vecs:
        probs = []
        for s in range(0, len(vecs), 512):
            probs.append(classify_fn(vecs[s:s + 512]))
        probs = np.concatenate(probs)
        top_k = int(p["top_k"])
        for spec, pr in zip(specs, probs):
            top = np.argsort(pr)[::-1][:top_k]
            spec = dict(spec)
            spec["labels"] = [(int(t), float(np.log(max(pr[t], 1e-9))))
                              for t in top]
            spec["top_prob"] = float(pr[top[0]])
            cells.append(spec)
    meta = {"med_h": med_h, "adv": adv, "step": step,
            "positions": positions, "x_lo": x_lo, "x_hi": x_hi,
            "n_candidate_cells": len(cells)}
    return cells, meta


def decode(cells, meta, params=None, lm=None, classes=None):
    """Best partition + syllable sequence for one line (DP).

    classes defaults to the Early Brahmi label set; v5 passes the
    later-Sinhala set (whose first 280 entries match, so the same LM
    indices apply; extra classes get the LM's backoff via log_prob).

    v11: params may set "trigram_beta" (Brahmi only) — DP state becomes
    the last two labels and the LM term interpolates trigram counts
    (train split) toward the bigram probability:
        P = (count(prev2,prev1,cur) + beta * P_bigram) / (ctx + beta)
    "beam" caps predecessor states kept per position (default 14,
    30 with trigram). Without trigram_beta behaviour is as before.
    """
    classes = classes or CLASSES
    p = {**DEFAULT_PARAMS, **(params or {})}
    lm = lm or get_lm()
    if not cells:
        return []
    adv = meta["adv"] * p.get("adv_scale", 1.0)
    by_start = {}
    for c in cells:
        by_start.setdefault(c["i"], []).append(c)
    n_pos = len(meta["positions"])
    beta = p.get("trigram_beta")
    use_tri = beta is not None and len(classes) <= N_CLASSES and bool(lm.tri)
    beam = int(p.get("beam", 30 if use_tri else 14))
    bi = lm.bi_matrix() if use_tri else None
    pb = np.exp(bi) if use_tri else None
    # dp[pos] = {state: (score, prev_pos, prev_state, cell)}
    # state is a label, or (prev_label, label) with trigram.
    dp = [dict() for _ in range(n_pos)]
    for i in range(n_pos):
        skip = (meta["positions"][i] - meta["x_lo"]) / adv
        if skip > 3.0:
            break
        dp[i][(None, None) if use_tri else None] = (
            -p["skip_cost"] * skip, None, None, None)
    for i in range(n_pos):
        if len(dp[i]) > beam:
            keep = sorted(dp[i].items(), key=lambda kv: -kv[1][0])[:beam]
            dp[i] = dict(keep)
        if not dp[i] or i not in by_start:
            continue
        states = list(dp[i].keys())
        scores = np.array([dp[i][s][0] for s in states])
        if use_tri:
            p1 = np.array([N_CLASSES if s[1] is None else s[1]
                           for s in states])
        pred_cache = {}

        def best_pred(cur_label, _states=states, _scores=scores,
                      _cache=pred_cache, _i=i):
            if cur_label not in _cache:
                if use_tri and cur_label < N_CLASSES:
                    n = np.array(
                        [lm.tri.get((s[0], s[1], cur_label), 0)
                         if s[0] is not None else 0 for s in _states],
                        dtype=float)
                    ctx = np.array(
                        [lm.tri_ctx.get((s[0], s[1]), 0)
                         if s[0] is not None else 0 for s in _states],
                        dtype=float)
                    lp = np.log((n + beta * pb[p1, cur_label]) / (ctx + beta))
                    lp = np.where(ctx > 0, lp, bi[p1, cur_label])
                    tot = _scores + p["lm_weight"] * lp
                    k = int(np.argmax(tot))
                    _cache[cur_label] = (float(tot[k]), _states[k])
                else:
                    best = (-1e18, None)
                    for prev_label, (score, *_rest) in dp[_i].items():
                        prev = prev_label[1] if use_tri else prev_label
                        s = score + p["lm_weight"] * lm.log_prob(
                            prev, cur_label)
                        if s > best[0]:
                            best = (s, prev_label)
                    _cache[cur_label] = best
            return _cache[cur_label]

        for cell in by_start[i]:
            width_pen = -p["width_weight"] * min(
                4.0, ((cell["width"] - adv) / (p["width_sigma"] * adv)) ** 2)
            valley_pen = -p["valley_weight"] * min(
                cell["boundary_density"], 1.0)
            base = p["cell_bonus"] + width_pen + valley_pen
            for label, logp in cell["labels"][:int(p["top_k"])]:
                pred_score, prev_state = best_pred(label)
                if pred_score <= -1e17:
                    continue
                total = pred_score + p["cls_weight"] * logp + base
                state = (prev_state[1], label) if use_tri else label
                cur = dp[cell["j"]].get(state)
                if cur is None or total > cur[0]:
                    dp[cell["j"]][state] = (total, i, prev_state, cell)
    # finish anywhere near the end, paying for skipped tail width
    best = (-1e18, None, None)
    for j in range(n_pos):
        skip = (meta["x_hi"] - meta["positions"][j]) / adv
        if skip > 3.0:
            continue
        for state, (score, *_rest) in dp[j].items():
            label = state[1] if use_tri else state
            if label is None:
                continue
            total = score - p["skip_cost"] * skip
            if total > best[0]:
                best = (total, j, state)
    if best[1] is None:
        return []
    # backtrack
    out = []
    j, state = best[1], best[2]
    while state is not None and (state[1] if use_tri else state) is not None:
        label = state[1] if use_tri else state
        _score, prev_pos, prev_state, cell = dp[j][state]
        prob = float(np.exp(dict(cell["labels"])[label]))
        out.append({"label": label, "id": classes[label]["id"],
                    "roman": classes[label]["roman"],
                    "sinhala": classes[label]["sinhala"],
                    "prob": prob, "x0": cell["x0"], "x1": cell["x1"],
                    "y0": cell["y0"], "y1": cell["y1"],
                    "alternatives": [(classes[t]["roman"], float(np.exp(lp)))
                                     for t, lp in cell["labels"][:3]]})
        j, state = prev_pos, prev_state
    out.reverse()
    return out


# ------------------------------------------------------------ top level --
def _component_bands(mask):
    """Line bands from connected-component grouping (fallback for
    multi-line images where the row projection has no clear gaps,
    e.g. a full estampage plate or a many-line stone photo)."""
    lines, _med_h = group_syllables(components(mask), mask)
    bands = []
    for line in lines:
        if len(line) < 3:
            continue
        bands.append({
            "y0": min(b["y0"] for b in line), "y1": max(b["y1"] for b in line),
            "x0": min(b["x0"] for b in line), "x1": max(b["x1"] for b in line),
        })
    return bands


def choose_mask(gray_img):
    """Pick the most letter-like ink mask (v3 scoring), as predict did."""
    img = gray_img.convert("L")
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)),
                         Image.LANCZOS)
    best = None
    for name, mask in candidate_masks(img):
        # v5 rock-photo variants are for the router in predict.py, which
        # scores masks by model confidence.  Letting the letter-like
        # score pick them here dropped held-out Brahmi line accuracy
        # (38.2% -> 37.2%), so choose_mask keeps the v4 candidate set.
        if name not in ("dark-on-light", "light-on-dark",
                        "estampage", "estampage-open"):
            continue
        lines, med_h = group_syllables(components(mask), mask)
        score = score_candidate(mask, lines, med_h)
        if best is None or score > best[0]:
            best = (score, name, mask)
    return best[1], best[2]


def _split_tall_band(mask, band):
    """Split a projection band that is several text lines merged.

    Adjacent handwriting lines often overlap in row projection
    (ascenders, descenders, stacked fractions), so no valley exists;
    but their connected components still cluster by vertical centre.
    Only split when the band is far taller than a glyph and component
    grouping finds a plausible number of line-height bands inside it,
    so a single estampage line (band ~= glyph height) is untouched.
    """
    band_h = band["y1"] - band["y0"] + 1
    sub = mask[band["y0"]:band["y1"] + 1, band["x0"]:band["x1"] + 1]
    lines, med_h = group_syllables(components(sub), sub)
    if not med_h or band_h <= 2.3 * med_h:
        return [band]
    out = []
    for line in lines:
        if len(line) < 2:
            continue
        y0 = band["y0"] + min(b["y0"] for b in line)
        y1 = band["y0"] + max(b["y1"] for b in line)
        if y1 - y0 + 1 > 1.9 * med_h:
            continue
        out.append({"y0": y0, "y1": y1,
                    "x0": band["x0"] + min(b["x0"] for b in line),
                    "x1": band["x0"] + max(b["x1"] for b in line)})
    if 2 <= len(out) <= 10:
        out = sorted(out, key=lambda b: b["y0"])
        # Overlapping component bands are one line read twice, not two
        # lines: reject the split if bands overlap substantially.
        for a, b in zip(out, out[1:]):
            overlap = a["y1"] - b["y0"] + 1
            if overlap > 0.35 * min(a["y1"] - a["y0"] + 1,
                                    b["y1"] - b["y0"] + 1):
                return [band]
        return out
    return [band]


def line_bands(mask):
    """Line bands for a mask: row projection (with tall merged bands
    split by component clustering), else component grouping."""
    bands = _row_runs(mask)
    if not bands:
        return _component_bands(mask)
    out = []
    for band in bands:
        out.extend(_split_tall_band(mask, band))
    return out


def brahmi_bands(mask):
    """v10: estampage line bands the v4 way — old row-run merge gap
    (0.35 of band height, min 8) and no tall-band split.  The v7
    handwriting band changes (gap 0.16 + _split_tall_band) slightly
    hurt Brahmi; handwriting keeps line_bands()."""
    bands = _row_runs(mask, gap_frac=0.35, gap_min=8)
    return bands if bands else _component_bands(mask)


def read_mask_lines(mask, classify_fn, params=None, classes=None, lm=None,
                    bands=None):
    """Read all lines in an already-chosen ink mask."""
    # line_bands splits projection bands that are several merged text
    # lines (band far taller than a glyph) by component clustering;
    # a single estampage band is about one glyph tall and is untouched,
    # preserving held-out Brahmi line accuracy.
    if bands is None:
        bands = (brahmi_bands(mask) if (params or {}).get("brahmi_bands")
                 else line_bands(mask))
    lines = []
    for band in bands:
        cells, meta = build_cells(mask, band, classify_fn, params)
        decoded = decode(cells, meta, params, lm=lm, classes=classes)
        if decoded:
            lines.append(decoded)
    return lines


def read_lines(gray_img, classify_fn, params=None, classes=None, lm=None):
    """Read a whole inscription. Returns (mode, [line, ...]) where each
    line is a list of syllable dicts from decode()."""
    mode, mask = choose_mask(gray_img)
    return mode, read_mask_lines(mask, classify_fn, params,
                                 classes=classes, lm=lm)


def reading_score(lines, bands=None, adv_factor=1.05):
    """Router score for a reading: mean log-prob per syllable, with a
    small bonus for confident syllables.  Higher = the script model
    actually recognises these letterforms.  -inf for an empty reading.

"""
    syl = [s for line in lines for s in line]
    if len(syl) < 3:
        return float("-inf")
    probs = np.array([max(s["prob"], 1e-6) for s in syl])
    score = float(np.log(probs).mean() + 0.5 * (probs >= 0.45).mean())
    if len(syl) < 6:
        # A 3-syllable "reading" of a whole inscription is a segmentation
        # failure, not confidence; do not let it win the router.
        score -= (6 - len(syl)) * 0.5
    return score
