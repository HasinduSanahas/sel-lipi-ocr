# Changelog

## Unreleased

- Docs: EXAMPLES.md held-out figures updated to the v10 results (Brahmi 40.4%, handwriting 19.7%).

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
