# Error analysis — how v10 fails (Day 4, 2027-01-01)

No new version today. Instead we analysed *how* the shipped v10 reader
fails, using validation data only (24 inscriptions, 420 syllables).
The run reproduces the known v10 validation number exactly:
**45.71% syllable accuracy, edit distance 228/420**.

## Where the 228 errors come from

| Error type | Count | Share |
| --- | ---: | ---: |
| Deletions (missed syllables) | 135 | 59.2% |
| Substitutions (wrong syllable) | 91 | 39.9% |
| Insertions (invented syllables) | 2 | 0.9% |

## What this means

- The model almost never invents syllables (2 insertions). Its main
  failure is **dropping** syllables it cannot segment or score.
- Substitutions are spread over **81 distinct confusion pairs**; the
  most frequent are na→śa and mi→ma, only 3 each. There is no single
  letter confusion to fix.
- Per inscription the behaviour is bimodal: **14 of 24 read at ≥50%**
  (best 100%), but **7 fall below 30%**, losing whole stretches.
- Conclusion: the bottleneck is **coverage on hard stones**
  (segmentation/recall), not classifier confusion. This also explains
  why decode-parameter tuning did not generalise (Day 3).

## Honest status

Held-out Brahmi accuracy remains **40.4%** (47 inscriptions,
751 syllables). v10 stays the shipped version. Next step: labelled
rock-photo data and a larger model.
