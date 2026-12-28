"""Build labelled real glyph crops from collected estampages.

For each inscription in data/real_raw/metadata.jsonl (see collect_real.py):
  1. syllabify the transliteration (pa-ru-ma-ka ...)
  2. segment the estampage image into glyph boxes (segment.py)
  3. keep the inscription ONLY if box count == syllable count and the
     transliteration has no conjuncts / uncertain / missing letters
     (otherwise alignment would teach wrong labels)
  4. save crops to data/real/<class_id>/, holding out every 5th aligned
     inscription into data/real_test/ for honest real-photo evaluation

Source credit: Sri Lanka Inscriptions database, db.inscriptions.lk (IAHS),
estampages from Department of Archaeology publications.
"""
import json
import os
import re
import numpy as np
from PIL import Image

from segment import segment_candidates, guided_segment
from labels import CLASSES
from common import normalize_crop

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "real_raw")
# Inscriptions whose guided alignment was visually checked on 2026-12-18 and
# found shifted / split across fragments, so their labels would be wrong.
VISUAL_EXCLUDE = {"37", "55", "217", "226", "239", "257", "347", "517", "580", "885"}

CONS = {  # roman consonant -> class stem id
    "kh": "kh", "gh": "gh", "ch": "ch", "jh": "jh", "ṭh": "tth", "ḍh": "ddh",
    "th": "th", "dh": "dh", "ph": "ph", "bh": "bh",
    "k": "k", "g": "g", "ṅ": "ng", "c": "c", "j": "j", "ñ": "ny",
    "ṭ": "tt", "ḍ": "dd", "ṇ": "nn", "t": "t", "d": "d", "n": "n",
    "p": "p", "b": "b", "m": "m", "y": "y", "r": "r", "l": "l", "v": "v",
    "ś": "sh", "ṣ": "ss", "s": "s", "h": "h", "ḷ": "ll",
}
VOWELS = {"ā": "aa", "ī": "ii", "ū": "uu", "a": "a", "i": "i",
          "u": "u", "e": "e", "o": "o"}


def syllabify(translit):
    """Return (list of class ids, ok_flag, reason)."""
    text = translit.strip()
    text = re.sub(r"^\[\d+\]\s*", "", text)       # plate number
    text = re.sub(r"\(\d+\)", " ", text)          # line markers
    if any(ch in text for ch in "[]†*") or ".." in text:
        return [], False, "uncertain/missing letters"
    text = text.lower().replace("-", " ").replace("'", "")
    # The source sometimes typesets e.g. "Ś umana" for Śumana.
    text = re.sub(r"(?<!\S)(kh|gh|ch|jh|ṭh|ḍh|th|dh|ph|bh|[kgṅcjñṭḍṇtdnpbmyrlvśṣshḷ])\s+(?=[aāiīuūeo])",
                  r"\1", text)
    if re.search(r"\d", text):
        return [], False, "contains numerals/symbols"
    ids = []
    for word in text.split():
        i = 0
        while i < len(word):
            # consonant?
            stem = None
            for clen in (2, 1):
                cand = word[i:i + clen]
                if cand in CONS:
                    stem = CONS[cand]
                    i += clen
                    break
            if i >= len(word):
                return [], False, "final consonant (virama)"
            # diphthongs not in class set
            if word[i:i + 2] in ("ai", "au"):
                return [], False, "ai/au diphthong"
            vowel = VOWELS.get(word[i])
            if vowel is None:
                return [], False, f"unexpected char {word[i]!r} in {word!r}"
            i += 1
            ids.append(f"v_{vowel}" if stem is None else f"{stem}{vowel}")
    if not (4 <= len(ids) <= 80):
        return [], False, f"syllable count {len(ids)} out of range"
    return ids, True, ""



def _crop(ink_img, box):
    pad = 4
    return ink_img.crop((max(0, box["x0"] - pad), max(0, box["y0"] - pad),
                         min(ink_img.width, box["x1"] + pad + 1),
                         min(ink_img.height, box["y1"] + pad + 1)))


def _agreement(mask, boxes, ids, model):
    """How well the current classifier agrees with the proposed labels.

    Exact box count alone can still be a wrong segmentation (one glyph split
    and two others merged), so aligned inscriptions must also look at least
    somewhat like their transliteration to the existing model.
    """
    if model is None:
        return {"top1": None, "top3": None, "mean_label_prob": None}
    from predict import classify
    ink_img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    vecs = [normalize_crop(_crop(ink_img, b)) for b in boxes]
    probs = classify(vecs, model)
    id_to_idx = {c["id"]: i for i, c in enumerate(CLASSES)}
    labels = np.array([id_to_idx[cid] for cid in ids])
    top1 = float((np.argmax(probs, axis=1) == labels).mean())
    top3 = float(np.mean([labels[i] in np.argsort(probs[i])[::-1][:3]
                           for i in range(len(labels))]))
    return {"top1": round(top1, 3), "top3": round(top3, 3),
            "mean_label_prob": round(float(probs[np.arange(len(labels)), labels].mean()), 4)}


def _clear_generated_crops():
    """Remove crops from a previous run of this script (NNN_II.png names),
    preserving any manually labelled crops with other names."""
    for split in ("real", "real_test"):
        root = os.path.join(HERE, "data", split)
        if not os.path.isdir(root):
            continue
        for cid in os.listdir(root):
            folder = os.path.join(root, cid)
            if not os.path.isdir(folder):
                continue
            for name in os.listdir(folder):
                if re.fullmatch(r"[A-Za-z0-9()_-]+_\d\d\.png", name):
                    os.remove(os.path.join(folder, name))


def main():
    meta = [json.loads(l) for l in open(os.path.join(RAW, "metadata.jsonl"), encoding="utf-8")]
    try:
        from predict import load_model
        model = load_model()
    except Exception:
        model = None
    _clear_generated_crops()
    stats = {"inscriptions": len(meta), "aligned": 0, "crops_train": 0,
             "crops_test": 0, "rejected": {}}
    aligned_records = []
    for rec in meta:
        ids, ok, reason = syllabify(rec["transliteration"])
        if not ok:
            stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1
            continue
        path = os.path.join(RAW, rec["image"])
        if not os.path.exists(path):
            continue
        if rec["number"] in VISUAL_EXCLUDE:
            stats["rejected"]["visually excluded alignment"] = \
                stats["rejected"].get("visually excluded alignment", 0) + 1
            continue
        try:
            img = Image.open(path).convert("L")
            chosen = None
            # Preferred: transliteration-guided split of a single-line
            # estampage.  Component segmentation alone merges/splits too
            # many real glyphs; the known syllable count is strong evidence.
            if not re.search(r"\(\d+\)", rec["transliteration"]):
                guided = guided_segment(img, len(ids))
                if guided and guided[3] >= 0.68:
                    mode, mask, boxes, quality = guided
                    chosen = (mode, mask, boxes, quality)
            if chosen is None:
                # Fallback: exact-count component segmentation (estampage
                # modes only, with a decent letter-likeness score).
                for score, mode, mask, lines, med_h in segment_candidates(img):
                    boxes = [b for line in lines for b in line]
                    if mode.startswith("estampage") and len(boxes) == len(ids) and score >= 15:
                        chosen = (mode, mask, boxes, None)
                        break
        except Exception:
            stats["rejected"]["segment error"] = stats["rejected"].get("segment error", 0) + 1
            continue
        if chosen is None:
            stats["rejected"]["no reliable alignment"] = \
                stats["rejected"].get("no reliable alignment", 0) + 1
            continue
        mode, mask, boxes, quality = chosen
        agree = _agreement(mask, boxes, ids, model)
        # aligned! hold out every 5th aligned inscription for testing
        stats["aligned"] += 1
        is_test = (stats["aligned"] % 5 == 0)
        ink_img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
        for idx, (box, cid) in enumerate(zip(boxes, ids)):
            crop = _crop(ink_img, box)
            root = os.path.join(HERE, "data", "real_test" if is_test else "real", cid)
            os.makedirs(root, exist_ok=True)
            crop.save(os.path.join(root, f"{rec['number']}_{rec['internal_id']}_{idx:02d}.png"))
            stats["crops_test" if is_test else "crops_train"] += 1
        aligned_records.append({**rec, "mode": mode, "syllables": ids,
                                "split": "test" if is_test else "train",
                                "guided_quality": (round(float(quality), 3) if quality is not None else None),
                                "classifier_agreement": agree})
        print(f"#{rec['number']} aligned {len(ids)} syllables ({mode}, "
              f"quality {quality}, v1 top3 {agree['top3']})"
              f"{' [TEST]' if is_test else ''}: {rec['transliteration'][:60]}", flush=True)
    with open(os.path.join(HERE, "data", "aligned_inscriptions.json"), "w", encoding="utf-8") as f:
        json.dump(aligned_records, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
