# Glossary

- **Sel lipi (සෙල් ලිපි)** — Sinhala for stone inscriptions.
- **Brahmi** — the ancient script used in early Sri Lankan
  inscriptions (Anuradhapura era onwards), ancestor of Sinhala.
- **Estampage** — an inked paper impression of an inscription;
  much cleaner to read than a rock photo.
- **Syllable accuracy** — share of reference syllables read
  correctly, after aligning output to reference by edit distance.
- **Deletion / substitution / insertion** — missed syllable /
  wrong syllable / invented syllable.
- **DP reader** — dynamic-programming line reader: segmentation
  candidates scored by the CNN plus a syllable language model.
- **CRNN+CTC** — convolutional + recurrent sequence reader trained
  with connectionist temporal classification.
- **Held-out set** — test data never used for tuning; the only
  basis for shipping a new version.
- **Validation set** — data used for tuning and error analysis;
  numbers here are optimistic and noisy.
