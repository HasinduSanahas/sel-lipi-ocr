# Model card — Sel Lipi OCR v10

## Intended use
Research reading assistant for Sri Lankan stone inscriptions
(early Brahmi, later Sinhala) and Sinhala handwriting.
Outputs are suggestions to check against the stone — not
authoritative readings.

## Architecture
CNN syllable classifier + DP line reader + syllable bigram LM
(Brahmi); CRNN+CTC ensemble (handwriting). Pure NumPy + Pillow
inference; weights in `model*.npz`.

## Performance (held-out)
- Brahmi whole inscriptions: **40.4%** syllable accuracy
  (47 inscriptions, 751 syllables).
- Handwriting lines: **19.7%** (123 held-out lines).
- Validation (tuning only): 45.71% Brahmi — do not quote as
  test performance. See EVALUATION.md.

## Limitations
Real rock photos, moss/shadow, joined cursive and medieval
letterforms fail often. 59.2% of validation errors are missed
syllables (ERROR-ANALYSIS.md). It does not read "any
inscription" and does not "never fail".

## Licence
Apache-2.0 with NOTICE credit. Training data not included.
