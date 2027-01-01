# How evaluation works

## Two different numbers — do not mix them
- **Validation** (24 inscriptions, 420 syllables): used for tuning
  and error analysis. v10 scores 45.71% here.
- **Held-out test** (47 inscriptions, 751 syllables): touched only
  for pre-registered comparisons. v10 scores **40.4%** here.
  This is the number quoted in the README.

## Metric
Syllable accuracy = 1 − (edit distance / reference syllables),
where edit distance counts deletions, substitutions and insertions
against the reference transcription.

## Why so strict?
On Day 2 a parameter change looked like +1.9 points on validation.
On Day 3 the held-out test showed it was actually worse
(38.3% vs 40.4%). Small validation sets are noisy; the held-out
set is the only gate for shipping a new version.

## Handwriting
123 held-out real handwriting lines; v10 ensemble scores 19.7%.
Joined cursive remains unreliable — see README honest limits.
