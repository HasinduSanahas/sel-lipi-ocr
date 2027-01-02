# Changelog

## v11 — 2027-01-02

Decode-only update; no new weights. Error analysis (Day 4) showed
59% of v10's validation errors were deletions — the reader missed
syllables entirely (predicted 287 of 420). Two changes, tuned on
validation only (24 train-split inscriptions, 420 syllables;
trigram counts excluded the validation inscriptions while tuning):

- **Trigram syllable LM** (train split, interpolated toward the
  bigram LM, beta 2, lm_weight 0.3, beam 30).
- **Higher cell_bonus** 2.0 → 3.5 with valley_weight 4.5,
  skip_cost 1.0 — encourages reading more syllables instead of
  skipping stretches.

Validation: edit 228 → 188 (45.7% → 55.2%). One pre-registered
held-out confirmation (47 inscriptions / 751 syllables, trigram
refit on the full train split as shipped): Brahmi DP
**40.4% → 43.7%** (edit 448 → 423). Handwriting unchanged at
19.7%. Known tradeoff: on the clean synthetic demo inscription
the higher cell bonus over-segments (extra inserted syllables);
real estampages improve. Still a research-stage reading
assistant, not a reliable inscription reader.

## v10 — 2026-12-29

Decode-only update; no new weights.

- **Brahmi regression fix:** the v7 fast cell normalization skipped
  speckle cleaning, so rock-pit specks distorted candidate cells
  (train/test mismatch). The Brahmi DP path again uses
  speckle-cleaned `normalize_crop` and the v4 line bands (row-run
  merge gap 0.35, no tall-band split). Handwriting bands/cells are
  unchanged. Brahmi reading is somewhat slower because of the
  speckle cleaning.
- **Brahmi DP tuning** (validation only): valley_weight 2.4 → 3.6,
  skip_cost 3.0 → 1.5, top_k 5 → 10.
- **Handwriting CTC tuning** (validation only): ensemble v9 weight
  0.35 → 0.2, blank-logit bias −1.5 → −1.0, greedy → beam search.
- Held-out results (same sets as before): Brahmi DP
  **38.2% → 40.4%** syllable accuracy (edit 464 → 448, 47
  inscriptions / 751 syllables); handwriting CTC ensemble
  **18.8% → 19.7%** (edit 2,205 → 2,179, 123 lines / 2,715
  syllables). Still a research-stage reading assistant, not a
  reliable inscription reader.

## v9 — 2026-12-19

Larger pure-NumPy CRNN (v8+v9 ensemble). Handwriting held-out
18.8%; Brahmi CTC ensemble 30.6% (DP remained the Brahmi default).
