"""CRNN+CTC line reader (v8, v9 ensemble): image -> syllable lines.

Uses the same ink-mask candidates and line bands as the v7 DP reader,
but each band is read by the sequence model in one pass instead of
being cut into syllable cells.  v9 ensembles the larger v9 CRNN with
the v8 CRNN (weighted log-probability average; weights and the
handwriting blank-logit bias were tuned on validation splits only,
see tune_decode_v9.py).  Only numpy + Pillow needed.
"""
import os

import numpy as np
from PIL import Image

from crnn import CRNN, ctc_beam_decode, ctc_greedy_decode
from labels import CLASSES as BRAHMI_CLASSES
from labels_handwriting import HANDWRITING_CLASSES
from line_reader import choose_mask, line_bands
from segment import candidate_masks
from train_crnn_v8 import LINE_H, mask_line_array

HERE = os.path.dirname(os.path.abspath(__file__))
_MODELS = {}
_CLASSES = {"brahmi": BRAHMI_CLASSES, "handwriting": HANDWRITING_CLASSES}
_FILES = {"brahmi": "model_crnn_brahmi.npz",
          "handwriting": "model_crnn_handwriting.npz"}
# (v9 weight, blank-logit bias) per script, validation-tuned
# v10 handwriting: weight 0.35->0.2, blank bias -1.5->-1.0, beam
_ENSEMBLE = {"brahmi": (0.65, 0.0), "handwriting": (0.2, -1.0)}


class _Ensemble:
    """Weighted log-probability average of the v9 and v8 CRNNs."""

    def __init__(self, script):
        self.v9 = CRNN.load(os.path.join(HERE, _FILES[script]))
        v8_path = os.path.join(HERE, f"model_crnn_{script}_v8.npz")
        self.v8 = CRNN.load(v8_path) if os.path.exists(v8_path) else None
        self.weight_v9, self.blank_bias = _ENSEMBLE[script]
        self.beam = script == "handwriting"  # v10 beam decode
        if self.v8 is None:
            self.weight_v9, self.blank_bias = 1.0, 0.0
        self.class_indices = self.v9.class_indices

    def forward(self, images):
        class _Out:
            pass
        out = _Out()
        logits9 = self.v9.forward(images).data
        if self.v8 is None:
            out.data = logits9
            return out

        def logp(x):
            x = x - x.max(axis=2, keepdims=True)
            return x - np.log(np.exp(x).sum(axis=2, keepdims=True))

        out.data = ((1 - self.weight_v9) * logp(self.v8.forward(images).data)
                    + self.weight_v9 * logp(logits9))
        return out
# mask modes tried per script (first = preferred order for tie-breaks)
_MODES = {
    "brahmi": ("dark-on-light", "estampage", "estampage-open",
               "light-on-dark", "dark-weak", "dark-strong", "dark-faint"),
    "handwriting": ("dark-on-light", "dark-adaptive", "dark-faint",
                    "dark-weak", "dark-strong", "estampage"),
}


def load_crnn(script):
    if script not in _MODELS:
        path = os.path.join(HERE, _FILES[script])
        if not os.path.exists(path):
            return None
        _MODELS[script] = _Ensemble(script)
    return _MODELS[script]


def read_array(model, arr):
    width = max(16, (arr.shape[1] + 7) // 8 * 8)
    img = np.zeros((1, LINE_H, width), np.float32)
    img[0, :, :arr.shape[1]] = arr
    logits = model.forward(img).data[0, :arr.shape[1] // 8].copy()
    logits[:, -1] += getattr(model, "blank_bias", 0.0)
    decode = ctc_beam_decode if getattr(model, "beam", False) \
        else ctc_greedy_decode
    ids, conf, confs = decode(logits)
    if getattr(model, "class_indices", None):
        ids = [model.class_indices[i] for i in ids]
    return ids, conf, confs


def _lines_from_mask(model, mask, classes):
    lines = []
    for band in line_bands(mask):
        ids, _mean_conf, confs = read_array(model, mask_line_array(mask, band))
        if not ids:
            continue
        lines.append([{
            "id": classes[i]["id"],
            "sinhala": classes[i]["sinhala"],
            "roman": classes[i]["roman"],
            "prob": float(confs[k]) if k < len(confs) else 0.0,
        } for k, i in enumerate(ids)])
    return lines


def _score(lines):
    syl = [s for line in lines for s in line]
    if len(syl) < 2:
        return float("-inf")
    probs = np.array([max(s["prob"], 1e-6) for s in syl])
    return float(np.log(probs).mean() + 0.5 * (probs >= 0.45).mean())


def read_crnn(path, script):
    """Returns (mode, lines) in predict.py line format, or (None, [])."""
    model = load_crnn(script)
    if model is None:
        return None, []
    classes = _CLASSES[script]
    img = Image.open(path).convert("L")
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)),
                         Image.LANCZOS)
    if script == "brahmi":
        # same mask choice as the v7 held-out evaluation, for comparability
        mode, mask = choose_mask(img)
        return mode, _lines_from_mask(model, mask, classes)
    best = None
    masks = dict(candidate_masks(img))
    for mode in _MODES[script]:
        if mode not in masks:
            continue
        lines = _lines_from_mask(model, masks[mode], classes)
        score = _score(lines)
        if best is None or score > best[0]:
            best = (score, mode, lines)
    if best is None:
        return None, []
    return best[1], best[2]
