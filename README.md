<div align="center">

![Sel Lipi OCR](banner.svg)

# Sel Lipi OCR 🇱🇰

**An experimental OCR reading assistant for Sri Lankan stone inscriptions (*sel lipi*) and Sinhala handwriting — pure NumPy + Pillow, no deep-learning framework.**
⭐ Star this repo if you find it useful — it helps more people discover Sri Lankan inscription research

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research%20experiment-orange)](#-honest-limits)

[Quick start](#-quick-start) · [How it works](#-how-it-works) · [Results](#-results) · [Limits](#-honest-limits) · [සිංහල](README_SI.md)

</div>

---

## ✨ What it reads

| Script | Era | Model |
|---|---|---|
| **Early Brahmi** | Anuradhapura-era inscriptions | CNN syllable classifier + DP line reader + syllable language model |
| **Later Sinhala** | Medieval → modern rounded letterforms | CNN trained on synthetic stone-damaged glyphs |
| **Sinhala handwriting** | Modern notes, maths symbols | CNN + CRNN+CTC sequence reader (v8/v9 ensemble) |

<div align="center">

| Inscription | Sinhala | Handwriting |
|---|---|---|
| ![Demo inscription](demo_inscription.png) | ![Demo Sinhala](demo_sinhala.png) | ![Demo handwriting](demo_handwriting.png) |


</div>

## 🚀 Quick start

```bash
pip install -r requirements.txt

python3 predict.py inscription.jpg                 # auto-detect script
python3 predict.py estampage.jpg --script brahmi
python3 predict.py note.jpg --script handwriting
python3 predict.py photo.jpg --script sinhala
python3 predict.py crop.png --char                 # one cropped syllable
```

> Low-confidence syllables are marked `(?)`. If no script model is
> confident, the tool says so instead of inventing a reading.

## 🧠 How it works

- **`predict.py`** — entry point, script router, reader selection (`--reader auto|dp|ctc`)
- **`line_reader.py`** — DP line reader: segmentation + CNN scoring + syllable bigram LM
- **`crnn.py` / `crnn_reader.py`** — pure-NumPy CRNN+CTC sequence reader (v8 + enlarged v9, ensembled)
- **`segment.py`, `common.py`, `labels*.py`** — ink masks, normalization, syllable classes (280 Brahmi / 457 Sinhala / 706 handwriting)
- **`train*.py`, `evaluate*.py`** — training & evaluation pipeline
- **`model*.npz`** — pretrained final weights

Training data (~193 MB of estampage crops & handwriting lines) is not included in this repo.

## 📊 Results

| Task | Held-out test | Score |
|---|---|---|
| Early Brahmi, whole inscriptions | 47 inscriptions, 751 syllables | **40.4%** syllable accuracy (DP reader) |
| Early Brahmi, CTC ensemble | same | 30.6% |
| Sinhala handwriting, real lines | 123 held-out lines | **19.7%** line accuracy (v8+v9 ensemble) |

## ⚠️ Honest limits

This is a research experiment, **not** a reliable inscription reader:

- Clear held-out estampages can read mostly correctly, but **real rock photos and cursive handwriting do not read reliably yet** — moss, shadows, ruled lines, joined cursive and medieval letterforms are the main failure modes.
- It will not read "any inscription" and it does not "never fail".
- Treat every output as a suggestion to check against the stone.

## 🗺️ Roadmap

- [ ] Larger labelled dataset — real rock-photo lines per period, especially medieval Sinhala
- [ ] Bigger sequence model (PyTorch) once more labelled lines exist
- [ ] 2D layout handling for fractions / roots / superscripts
- [ ] CTC reader for later Sinhala

## 🇱🇰 සිංහල විස්තරය

සම්පූර්ණ සිංහල විස්තරය: **[README_SI.md](README_SI.md)**

## 📄 License

Apache-2.0 — see [LICENSE](LICENSE). © 2026 Hasindu Sanahas

<div align="center">
<sub>Built in Sri Lanka 🇱🇰 · Contributions, labelled inscription photos and ideas welcome!</sub>
</div>
⭐ Star this repo if you find it useful — it helps more people discover Sri Lankan inscription research

## Ways to help

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for how to test the demo and contribute labelled inscription data.
- Pick up a [good first issue](https://github.com/HasinduSanahas/sel-lipi-ocr/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or share honest test results from a clear estampage.
- Read the [FAQ](docs/FAQ.md) and [worked examples](docs/EXAMPLES.md) — scripts covered, honest limits, and how to contribute labelled photos — and star and share the repo so more people interested in Sri Lankan inscription research can find it.


## Documentation index

- [Examples](docs/EXAMPLES.md) — demo inputs, outputs, and held-out figures.
- [Changelog](CHANGELOG.md) — release and documentation changes.
- [Contributing](CONTRIBUTING.md) — how to propose a change.
- [Security](SECURITY.md) — how to report a problem safely.

- [Error analysis](docs/ERROR-ANALYSIS.md) — Day 4 error analysis.
- [Research log](docs/RESEARCH-LOG.md) — research notes and decisions.
- [Data collection](docs/DATA-COLLECTION.md) — how labelled data is collected.
- [Evaluation](docs/EVALUATION.md) — evaluation protocol.
- [Glossary](docs/GLOSSARY.md) — terms used in this project.
- [2027 roadmap](docs/ROADMAP-2027.md) — plans for 2027.
