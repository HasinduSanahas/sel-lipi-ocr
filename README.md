# Sel Lipi OCR 🇱🇰

An experimental OCR reading assistant for Sri Lankan stone
inscriptions (*sel lipi*) and Sinhala handwriting — pure NumPy +
Pillow, no deep-learning framework. Research stage: output is a
suggestion to check against the stone, not a reliable reading.

## Results (held-out, v11)

| Task | Held-out test | Score |
|---|---|---|
| Early Brahmi, whole inscriptions (DP reader) | 47 inscriptions, 751 syllables | **43.7%** syllable accuracy (edit 423) |
| Sinhala handwriting, real lines (CTC ensemble) | 123 held-out lines, 2,715 syllables | **19.7%** (edit 2,179) |

v11 is a decode-only update: a trigram syllable language model
(train split) plus a higher per-syllable bonus, fixing the
under-reading (missed syllables) that dominated v10's errors.
Validation-tuned, confirmed once on held-out. See CHANGELOG.md. Full Sinhala documentation:
README_SI.md.

## Quick start

```
pip install -r requirements.txt
python3 predict.py inscription.jpg                 # auto-detect script
python3 predict.py estampage.jpg --script brahmi
python3 predict.py note.jpg --script handwriting
```

Low-confidence syllables are marked `(?)`.
