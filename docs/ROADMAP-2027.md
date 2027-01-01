# Roadmap 2027

## Now (evidence-based)
Day 4 error analysis shows 59.2% of errors are deletions:
coverage on hard stones is the bottleneck.

## Next steps, in order
1. **Labelled rock-photo dataset** — real photos with line
   transcriptions, split by period. See DATA-COLLECTION.md.
2. **Segmentation recall** — improve line/cell detection on
   weathered stone before touching the classifier.
3. **Larger sequence model** (PyTorch) once labelled lines exist.
4. **Later Sinhala CTC reader** for medieval letterforms.
5. **Web demo polish** for non-technical users, with honest
   confidence display.

## Non-goals
- Claiming the model reads "any inscription".
- Shipping versions without held-out improvement.
- Training on data without a clear right to use it.
