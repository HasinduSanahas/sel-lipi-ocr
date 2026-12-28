# Sel Lipi OCR 🇱🇰

An experimental OCR **reading assistant** for Sri Lankan stone inscriptions
(*sel lipi*) and Sinhala handwriting — written in pure **NumPy + Pillow**,
no deep-learning framework required.

It reads three kinds of script:

- **Early Brahmi** (Anuradhapura-era inscriptions) — CNN syllable classifier
  trained on real estampage crops + synthetic glyphs, with a DP line reader
  and a syllable language model.
- **Later Sinhala** (medieval-to-modern rounded letterforms) — CNN trained
  on synthetic stone-damaged glyphs.
- **Sinhala handwriting** (incl. Latin letters, digits and maths symbols) —
  CNN + a CRNN+CTC sequence line reader (v8/v9 ensemble) that reads a whole
  line without cutting syllables.

![Demo inscription](demo_inscription.png)
![Demo Sinhala](demo_sinhala.png)
![Demo handwriting](demo_handwriting.png)

## Quick start

```bash
pip install -r requirements.txt

python3 predict.py inscription.jpg                 # auto-detect script
python3 predict.py estampage.jpg --script brahmi
python3 predict.py note.jpg --script handwriting
python3 predict.py photo.jpg --script sinhala
python3 predict.py crop.png --char                 # one cropped syllable
python3 predict.py photo.jpg --invert              # force light-on-dark
```

Low-confidence syllables are marked `(?)`. If neither script model is
confident, the tool says so instead of inventing a reading.

## How it works

- `predict.py` — main entry point, script router, reader selection
  (`--reader auto|dp|ctc`)
- `line_reader.py` — DP (dynamic-programming) line reader: segmentation +
  CNN scoring + syllable bigram LM (`syllable_lm.json`)
- `crnn.py` / `crnn_reader.py` — pure-NumPy CRNN+CTC sequence reader
  (v8 + enlarged v9, ensembled)
- `segment.py`, `common.py`, `labels*.py` — ink masks, normalization,
  syllable class sets (280 Early Brahmi / 457 later Sinhala / 706 handwriting)
- `train*.py`, `evaluate*.py`, `build_*.py`, `collect_real.py` — training
  and evaluation pipeline (training data not included, see below)
- `model*.npz` — pretrained final weights for each script/reader

Training data (real estampage crops, handwriting lines, synthetic sets,
~193 MB) is **not** included in this repo.

## Honest limits ⚠️

This is a research experiment, **not** a reliable inscription reader:

- Early Brahmi, held-out whole inscriptions: **38.2% syllable accuracy**
  (DP reader; CTC ensemble 30.6%, so DP stays the default there).
- Sinhala handwriting, held-out real lines: **18.8% line accuracy**
  (v8+v9 CTC ensemble, vs 15.9% for v8 alone).
- Clear held-out estampages can read mostly correctly, but **real rock
  photos and real cursive handwriting do not read reliably yet** — moss,
  shadows, ruled lines, joined cursive and medieval letterforms are the
  main failure modes.
- It will not read "any inscription" and it does not "never fail".
  Treat every output as a suggestion to check against the stone.

## Roadmap

- Larger labelled dataset: real rock-photo inscription lines per period,
  especially medieval Sinhala
- Bigger sequence model (PyTorch) once more labelled lines exist
- 2D layout handling for fractions / roots / superscripts in handwriting
- CTC reader for later Sinhala

## සිංහල විස්තරය

සම්පූර්ණ සිංහල විස්තරය: [README_SI.md](README_SI.md)

## License

MIT — see [LICENSE](LICENSE). © 2026 Hasindu Sanahas
