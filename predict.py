"""Read a sel-lipi inscription / Sinhala handwriting image (v9).

Usage:
    python3 predict.py inscription.jpg          # auto-detect script
    python3 predict.py note.jpg --script handwriting
    python3 predict.py photo.jpg --script sinhala
    python3 predict.py estampage.jpg --script brahmi
    python3 predict.py crop.png --char          # one cropped syllable
    python3 predict.py photo.jpg --invert       # force light-on-dark
    python3 predict.py photo.jpg --components   # old v3 component reader
    python3 predict.py estampage.jpg --script brahmi --reader ctc
    python3 predict.py note.jpg --script handwriting --reader ctc

v8 added a CRNN+CTC sequence line reader (crnn.py / crnn_reader.py,
pure NumPy) for Early Brahmi and Sinhala handwriting: whole line in,
syllable sequence out, no syllable cutting.  v9 enlarges that CRNN
(channels 24/48/64, GRU hidden 96; the approved PyTorch download
timed out again, so it is still pure NumPy) and ensembles it with
the v8 CRNN.  --reader auto (default) uses CTC for handwriting
(held-out 123 real lines: ensemble 18.8% vs v8 15.9%) and the v7 DP
reader elsewhere (Brahmi held-out: DP 38.2% vs CTC ensemble 30.6%,
so DP stays default there).  --reader dp|ctc forces one.

v7 has three script models sharing one DP line reader (line_reader.py):
  * Sinhala handwriting: CNN trained on synthetic handwriting-style
    data PLUS real aligned crops from a public handwritten-line
    dataset, 706 classes (Sinhala syllables incl. ee/oo/ru, Latin
    letters, digits, maths symbols incl. integral/Greek/inequalities).
    v7 also splits merged text lines, removes ruled lines, and tries
    faint-ink/adaptive masks for whiteboard and coloured paper.
    Real cursive handwriting is still harder than its test scores;
    use --script handwriting for notes.
  * (v5 models below, unchanged)
  * Early Brahmi (Anuradhapura era): v4 CNN, trained on real estampage
    crops + synthetic glyphs.  (A v4+v3 ensemble improved single-crop
    top-3 but hurt whole-line accuracy, 37.2% -> 35.8%, so it is not
    used.)
  * Later Sinhala (medieval-to-modern rounded letterforms, incl.
    hal-kirima and ae/ai/au classes): CNN trained on synthetic
    stone-damaged Sinhala glyphs (no labelled real later-Sinhala crops
    were available, so real medieval letterforms are harder than its
    synthetic test score suggests).
The router reads the inscription with both models and keeps the reading
whose syllables the model recognises with higher confidence; if neither
is confident it says so instead of inventing a reading.  Several ink
masks (dark/light, weak/strong threshold, smoothed) are tried for rock
photos.  Low-confidence syllables are marked (?).
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageOps

from labels import CLASSES
from common import normalize_crop
from segment import candidate_masks, components, group_syllables, \
    score_candidate, segment

HERE = os.path.dirname(os.path.abspath(__file__))
SINHALA_PARAMS = {"adv_factor": 1.18, "width_sigma": 0.6}
# Handwriting: narrower/variable advance (symbols, digits), weaker LM
# (maths sequences are not inscription syllable sequences).
# adv/cell_bonus tuned on 6 held-out real handwriting lines (v7):
# glyph-component height underestimates syllable advance in cursive
# writing, and the v6 bonus split every syllable in two.
HANDWRITING_PARAMS = {"adv_factor": 1.3, "width_sigma": 0.8,
                      "lm_weight": 0.1, "cell_bonus": 0.5}


def load_model():
    # v4 fine-tuned CNN > v3 CNN > v2 MLP, whichever is present
    for name in ("model_cnn_v4.npz", "model_cnn.npz"):
        cnn_path = os.path.join(HERE, name)
        if os.path.exists(cnn_path):
            from cnn import load_cnn
            return ("cnn", load_cnn(cnn_path))
    path = os.path.join(HERE, "model.npz")
    if not os.path.exists(path):
        sys.exit("model.npz not found - run: python3 train.py")
    d = np.load(path)
    return d["W1"], d["b1"], d["W2"], d["b2"]


def classify(vecs, model):
    if isinstance(model, tuple) and model and isinstance(model[0], str) \
            and model[0] == "cnn":
        from cnn import classify_cnn
        return classify_cnn(vecs, model[1])
    W1, b1, W2, b2 = model
    x = np.stack(vecs).astype(np.float32)
    h = np.maximum(0, x @ W1 + b1)
    z = h @ W2 + b2
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p


def _cnn_fn(*names):
    """Classify function averaging the named CNN weight files present."""
    from cnn import classify_cnn, load_cnn
    weights = [load_cnn(os.path.join(HERE, n)) for n in names
               if os.path.exists(os.path.join(HERE, n))]
    if not weights:
        return None

    def fn(vecs):
        return np.mean([classify_cnn(vecs, w) for w in weights], axis=0)
    return fn


def script_models():
    """{script: (classify_fn, classes, params, label_si)} for present models."""
    from labels_sinhala import SINHALA_CLASSES
    models = {}
    brahmi = _cnn_fn("model_cnn_v4.npz")
    if brahmi is not None:
        # v11: trigram LM + higher cell_bonus (deletions were the main
        # error); validation-tuned, held-out Brahmi 40.4% -> 43.7%.
        models["brahmi"] = (brahmi, CLASSES,
                            {"cell_bonus": 3.5, "valley_weight": 4.5,
                             "skip_cost": 1.0, "top_k": 10, "beam": 30,
                             "trigram_beta": 2, "lm_weight": 0.3,
                             "clean_cells": True, "brahmi_bands": True},
                            "මුල් බ්‍රාහ්මී (Early Brahmi)")
    sinhala = _cnn_fn("model_sinhala.npz")
    if sinhala is not None:
        models["sinhala"] = (sinhala, SINHALA_CLASSES, SINHALA_PARAMS,
                             "පසුකාලීන සිංහල (later Sinhala)")
    handwriting = _cnn_fn("model_handwriting.npz")
    if handwriting is not None:
        from labels_handwriting import HANDWRITING_CLASSES
        models["handwriting"] = (handwriting, HANDWRITING_CLASSES,
                                 HANDWRITING_PARAMS,
                                 "අත් අකුරු සිංහල (Sinhala handwriting)")
    return models


def _print_lines(lines):
    for li, line in enumerate(lines, 1):
        roman_parts, sinhala_parts, detail = [], [], []
        for i, syl in enumerate(line):
            mark = "" if syl["prob"] >= 0.45 else "(?)"
            roman_parts.append(syl["roman"] + mark)
            sinhala_parts.append(syl["sinhala"] + mark)
            alts = ", ".join(f"{r} {p*100:.0f}%"
                             for r, p in syl.get("alternatives",
                                                 [(syl["roman"],
                                                   syl["prob"])]))
            detail.append(f"  {i+1:2d}. {syl['sinhala']}  [{alts}]")
        print(f"--- පේළිය {li} ---")
        print("Roman  :", "".join(roman_parts))
        print("සිංහල  :", "".join(sinhala_parts))
        print("\n".join(detail))
        low = sum(1 for syl in line if syl["prob"] < 0.45)
        if low > len(line) / 2:
            print("(විශ්වාසය අඩු අකුරු වැඩියි — මේක තහවුරු කරපු කියවීමක් "
                  "නෙවෙයි, අනුමාන ටිකක් විතරයි.)")


def _ranked_masks(img):
    """Candidate ink masks, most letter-like first (v3 scoring)."""
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)),
                         Image.LANCZOS)
    ranked = []
    for name, mask in candidate_masks(img):
        lines, med_h = group_syllables(components(mask), mask)
        ranked.append((score_candidate(mask, lines, med_h), name, mask))
    ranked.sort(key=lambda t: -t[0])
    return ranked


def _family_masks(ranked):
    """Best mask of each family (dark / light / estampage).

    The letter-like ranking alone is fooled by rock texture (dark moss
    patches look like estampage bands), so the router must try each
    polarity family and let model confidence decide.
    """
    out, seen = [], set()
    for score, name, mask in ranked:
        family = name.split("-")[0]
        if family in seen:
            continue
        seen.add(family)
        out.append((name, mask, score))
    return out


def read_routed(path, script="auto", invert=False):
    """v5 router: try script models x ink masks, keep the most
    confidently recognised reading.  Returns (script, mode, lines, scores)."""
    from line_reader import read_mask_lines, reading_score
    img = Image.open(path).convert("L")
    if invert:
        img = ImageOps.invert(img)
    models = script_models()
    if script != "auto":
        models = {script: models[script]} if script in models else {}
    if not models:
        sys.exit("no script model found - train one first "
                 "(train_cnn_v4.py / train_sinhala.py)")
    from line_reader import brahmi_bands, choose_mask, line_bands
    ranked = _ranked_masks(img)
    families = _family_masks(ranked)
    # Candidates: Brahmi on the exact v4 mask choice (preserves its
    # held-out line accuracy; confidence-based family choice measurably
    # hurt it), Sinhala on one mask per polarity family (rock texture
    # fools the letter-like ranking, so families must all be tried).
    # Probe = DP-read up to two representative bands per candidate;
    # then read the whole inscription with the winner, plus the other
    # script as fallback if the winner reads nothing confidently.
    candidates = []  # (script, mode, mask, prior)
    if "brahmi" in models:
        mode, mask = choose_mask(img)
        candidates.append(("brahmi", mode, mask, 0.8))
        if script == "brahmi":
            candidates += [("brahmi", m, mk,
                            0.015 * max(-40.0, min(40.0, ls)))
                           for m, mk, ls in families if m != mode]
    for extra in ("sinhala", "handwriting"):
        if extra in models:
            # slight prior against handwriting in auto mode so it does
            # not steal clear inscription readings
            offset = -0.15 if extra == "handwriting" and script == "auto" \
                else 0.0
            if extra == "handwriting":
                # Try every dark threshold variant as well as the
                # family masks: the family-best dark mask can be empty
                # on coloured paper, while on a real sticky note the
                # light mask (paper between pen strokes) segmented
                # better than any dark mask.  Model confidence decides.
                seen_modes = {m for m, _mk, _ls in families}
                candidates += [(extra, m, mk,
                                offset + 0.015 * max(-40.0, min(40.0, ls)))
                               for m, mk, ls in families]
                # cap probe cost: best 5 dark variants by letter-like
                # score (probing every variant took minutes per photo)
                dark_ranked = [(ls, m, mk) for ls, m, mk in ranked
                               if m.startswith("dark")][:5]
                candidates += [(extra, m, mk,
                                offset + 0.015 * max(-40.0, min(40.0, ls)))
                               for ls, m, mk in dark_ranked
                               if m not in seen_modes]
            else:
                candidates += [(extra, m, mk,
                                offset + 0.015 * max(-40.0, min(40.0, ls)))
                               for m, mk, ls in families]
    probe = {}   # (script, mode) -> (score, lines, probe_bands, bands, mask)
    for name, mode, mask, prior in candidates:
        bands = brahmi_bands(mask) if name == "brahmi" else line_bands(mask)
        if not bands:
            continue
        heights = np.array([b["y1"] - b["y0"] + 1 for b in bands],
                           dtype=float)
        med_h = float(np.median(heights))
        ranked_bands = sorted(
            bands,
            key=lambda b: -(b["x1"] - b["x0"]) *
            np.exp(-abs((b["y1"] - b["y0"] + 1) - med_h) / med_h))
        probe_bands = sorted(ranked_bands[:2], key=lambda b: b["y0"])
        fn, classes, params, _label = models[name]
        lines = read_mask_lines(mask, fn, params, classes=classes,
                                bands=probe_bands)
        probe[(name, mode)] = (reading_score(lines) + prior, lines,
                               probe_bands, bands, mask)
    if not probe:
        return (next(iter(models)), families[0][0] if families else "none",
                [], {})
    order = sorted(probe, key=lambda k: -probe[k][0])
    best = None
    scores = {}
    # v7: a 2-band probe can pick the wrong ink mask for a whole note
    # (faint lines, coloured paper, whiteboard), so handwriting gets up
    # to 3 mask candidates fully read and confidence decides; Brahmi
    # keeps its single v4 mask choice (accuracy + speed).
    max_tries = {"brahmi": 1, "sinhala": 2, "handwriting": 2}
    tried = {}
    for name, mode in order:
        if tried.get(name, 0) >= max_tries.get(name, 1):
            continue
        tried[name] = tried.get(name, 0) + 1
        _ps, probe_lines, probe_bands, bands, mask = probe[(name, mode)]
        fn, classes, params, _label = models[name]
        if name == "handwriting" and len(bands) > 16:
            # doodles/frame/texture bands on a whiteboard photo: keep
            # the 16 bands with most ink, in reading order
            ink = [int(mask[b["y0"]:b["y1"] + 1,
                            b["x0"]:b["x1"] + 1].sum()) for b in bands]
            keep = sorted(np.argsort(ink)[-16:].tolist())
            bands = [bands[i] for i in keep]
        if len(probe_bands) >= len(bands):
            lines = probe_lines
        else:
            lines = read_mask_lines(mask, fn, params, classes=classes,
                                    bands=bands)
        score = reading_score(lines)
        scores[name] = score
        if best is None or score > best[0]:
            best = (score, name, mode, lines)
        if best[0] > -0.9:
            break
    return best[1], best[2], best[3], scores


def read_inscription_components(path, model, invert=False):
    img = Image.open(path).convert("L")
    if invert:
        img = ImageOps.invert(img)
    mode, mask, lines, med_h = segment(img)
    print(f"(segmentation: {mode})")
    if not lines:
        print("අකුරු හමු වුණේ නැහැ. Photo එකේ contrast එක / ආලෝකය බලන්න, "
              "ලිපිය විතරක් crop කරලා ආයෙත් දාන්න.")
        return
    ink_img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    for li, line in enumerate(lines, 1):
        vecs, advances = [], []
        prev_x0 = None
        for b in line:
            pad = 4
            crop = ink_img.crop((max(0, b["x0"] - pad), max(0, b["y0"] - pad),
                                 min(ink_img.width, b["x1"] + pad + 1),
                                 min(ink_img.height, b["y1"] + pad + 1)))
            vecs.append(normalize_crop(crop))
            advances.append(0 if prev_x0 is None else b["x0"] - prev_x0)
            prev_x0 = b["x0"]
        probs = classify(vecs, model)
        med_adv = np.median(advances[1:]) if len(advances) > 1 else 10
        roman_parts, sinhala_parts, detail = [], [], []
        for i, p in enumerate(probs):
            top = np.argsort(p)[::-1][:3]
            best = CLASSES[top[0]]
            conf = float(p[top[0]])
            if i > 0 and advances[i] > 1.38 * med_adv:
                roman_parts.append(" ")
                sinhala_parts.append(" ")
            mark = "" if conf >= 0.55 else "(?)"
            roman_parts.append(best["roman"] + mark)
            sinhala_parts.append(best["sinhala"] + mark)
            alts = ", ".join(f"{CLASSES[t]['roman']} {p[t]*100:.0f}%" for t in top)
            detail.append(f"  {i+1:2d}. {best['sinhala']}  [{alts}]")
        print(f"--- පේළිය {li} ---")
        print("Roman  :", "".join(roman_parts))
        print("සිංහල  :", "".join(sinhala_parts))
        print("\n".join(detail))


def read_inscription(path, model=None, invert=False, components=False,
                     script="auto", reader="auto"):
    if reader == "auto":
        reader = "ctc" if script == "handwriting" else "dp"
    if reader == "ctc":
        if script not in ("brahmi", "handwriting"):
            sys.exit("--reader ctc needs --script brahmi or "
                     "--script handwriting")
        from crnn_reader import read_crnn
        mode, lines = read_crnn(path, script)
        label = script_models().get(script, (None, None, None, script))[3]
        print(f"(segmentation: {mode}, script: {label}, reader: CRNN+CTC)")
        if not lines:
            print("අකුරු හමු වුණේ නැහැ. Photo එකේ contrast එක / ආලෝකය "
                  "බලන්න, ලිපිය විතරක් crop කරලා ආයෙත් දාන්න.")
            return
        _print_lines(lines)
        syl = [s for line in lines for s in line]
        if syl and np.mean([s["prob"] >= 0.45 for s in syl]) <= 0.5:
            print("(විශ්වාසය අඩුයි — මේ ලිපියේ අකුරු model එක දන්න "
                  "letterform වලට වඩා වෙනස් වෙන්න පුළුවන්. "
                  "මේක කියවීමක් විදිහට ගන්න එපා.)")
        return
    if components:
        return read_inscription_components(path, model or load_model(),
                                           invert=invert)
    chosen, mode, lines, scores = read_routed(path, script=script,
                                              invert=invert)
    models = script_models()
    label = models[chosen][3] if chosen in models else chosen
    score_txt = ", ".join(f"{k} {v:.2f}" for k, v in sorted(scores.items()))
    print(f"(segmentation: {mode}, script: {label}, router scores: "
          f"{score_txt})")
    if not lines:
        print("අකුරු හමු වුණේ නැහැ. Photo එකේ contrast එක / ආලෝකය බලන්න, "
              "ලිපිය විතරක් crop කරලා ආයෙත් දාන්න.")
        return
    _print_lines(lines)
    syl = [s for line in lines for s in line]
    if syl and np.mean([s["prob"] >= 0.45 for s in syl]) <= 0.5:
        print("(දෙකම script model වල විශ්වාසය අඩුයි — මේ ලිපියේ අකුරු "
              "model එක දන්න letterform වලට වඩා වෙනස් වෙන්න පුළුවන්. "
              "මේක කියවීමක් විදිහට ගන්න එපා.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--char", action="store_true",
                    help="image is one cropped syllable")
    ap.add_argument("--invert", action="store_true",
                    help="force light-on-dark")
    ap.add_argument("--components", action="store_true",
                    help="old v3 connected-component reader (Brahmi)")
    ap.add_argument("--reader", choices=["auto", "dp", "ctc"],
                    default="auto",
                    help="line reader: auto (default) = CTC for "
                         "handwriting, v7 DP reader otherwise; "
                         "dp/ctc forces one (ctc: brahmi/handwriting)")
    ap.add_argument("--script",
                    choices=["auto", "brahmi", "sinhala", "handwriting"],
                    default="auto", help="script model (default: auto-detect)")
    args = ap.parse_args()
    if args.char:
        img = Image.open(args.image).convert("L")
        models = script_models()
        if args.script != "auto":
            models = {args.script: models[args.script]}
        for name, (fn, classes, _params, label) in models.items():
            best = None
            for cand_label, cand in [("dark-on-light", img),
                                     ("light-on-dark",
                                      ImageOps.invert(img))]:
                if args.invert and cand_label == "dark-on-light":
                    continue
                p = fn([normalize_crop(cand)])[0]
                if best is None or p.max() > best[1].max():
                    best = (cand_label, p)
            print(f"[{label}] ({best[0]})")
            p = best[1]
            for t in np.argsort(p)[::-1][:5]:
                c = classes[t]
                print(f"{c['sinhala']}  {c['roman']:6s}  {p[t]*100:.1f}%")
    else:
        read_inscription(args.image, invert=args.invert,
                         components=args.components, script=args.script,
                         reader=args.reader)


if __name__ == "__main__":
    main()
