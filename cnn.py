"""CNN inference (numpy only) for model_cnn.npz weights from train_cnn.py."""
import numpy as np

from train_cnn import conv_forward, pool_forward
from train import softmax


def load_cnn(path):
    d = np.load(path)
    return {k: d[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")}


def classify_cnn(vecs, weights):
    x = np.stack(vecs).astype(np.float32)
    n = len(x)
    img = x.reshape(n, 1, 24, 24)
    a1, _ = conv_forward(img, weights["W1"], weights["b1"], pad=2)
    p1, _ = pool_forward(np.maximum(0, a1))
    a2, _ = conv_forward(p1, weights["W2"], weights["b2"], pad=1)
    p2, _ = pool_forward(np.maximum(0, a2))
    flat = p2.reshape(n, -1)
    h = np.maximum(0, flat @ weights["W3"] + weights["b3"])
    return softmax(h @ weights["W4"] + weights["b4"])
