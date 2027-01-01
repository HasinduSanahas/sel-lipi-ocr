# Daily research log

Honest daily notes. A day with no improvement is still recorded —
no dressed-up numbers.

## Day 2 — 2026-12-30
Decode-parameter sweep on validation only (24 inscriptions,
420 syllables). Shipped v10 params: 45.71% (edit 228/420).
Default params: 47.62% (edit 220/420) — a +1.9 pt candidate
needing held-out confirmation. Nothing published.

## Day 3 — 2026-12-31
Held-out confirmation of the Day 2 candidate (47 inscriptions,
751 syllables, pre-registered comparison only): candidate 38.3%
(edit 463) vs v10 40.4% (edit 448). Candidate failed — validation
noise. No v11; v10 stays shipped best.

## Day 4 — 2027-01-01
Error analysis of v10 on validation data: 59.2% of errors are
deletions. Bottleneck is coverage on hard stones, not letter
confusion. See [ERROR-ANALYSIS.md](ERROR-ANALYSIS.md).

## Rules
- Held-out set is touched only for pre-registered comparisons.
- A new version ships only on a real held-out improvement.
- Validation numbers are never presented as held-out results.
