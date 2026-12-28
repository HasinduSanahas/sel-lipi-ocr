"""CRNN + CTC sequence line reader (v8/v9), pure NumPy.

Architecture (input: grayscale line, height 32, ink = 1.0), with
configurable widths (v8: channels 16/32/48, proj 64, hidden 64;
v9: channels 24/48/64, proj 96, hidden 96):
  conv 1->C1, ReLU, maxpool 2x2
  conv C1->C2, ReLU, maxpool 2x2
  conv C2->C3, ReLU, maxpool 2x2     (4 x W/8)
  reshape (4*C3, T) -> linear -> proj (keeps vertical position info)
  bidirectional GRU, hidden each way
  linear 2*hidden -> n_classes + 1 (CTC blank = last index)

Training uses a small reverse-mode autograd implemented here (matmul,
conv via im2col, maxpool, GRU gates, CTC gradient injected at logits),
so neither training nor inference needs PyTorch/TensorFlow -- only
numpy + Pillow, like the rest of the project.  (PyTorch CPU wheel
download was attempted for v8 and again for v9 with the user's
approval; both times the runtime approval card timed out and the
download did not complete, so this NumPy implementation was scaled
up instead and keeps the zip dependency-light.)
"""
import numpy as np

HIDDEN = 64
PROJ = 64


# ---------------------------------------------------------------- autograd --
class Tensor:
    __slots__ = ("data", "grad", "_backward", "_prev")

    def __init__(self, data, _prev=()):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = _prev

    @property
    def shape(self):
        return self.data.shape

    def backward(self):
        # iterative topological sort (GRU graph is >1000 nodes deep)
        topo, seen = [], set()
        stack = [(self, False)]
        while stack:
            t, expanded = stack.pop()
            if expanded:
                topo.append(t)
                continue
            if id(t) in seen:
                continue
            seen.add(id(t))
            stack.append((t, True))
            for p in t._prev:
                stack.append((p, False))
        for t in reversed(topo):
            t._backward()


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


def t_add(a, b):
    out = Tensor(a.data + b.data, (a, b))

    def bw():
        a.grad += _unbroadcast(out.grad, a.shape)
        b.grad += _unbroadcast(out.grad, b.shape)

    out._backward = bw
    return out


def t_mul(a, b):
    out = Tensor(a.data * b.data, (a, b))

    def bw():
        a.grad += _unbroadcast(out.grad * b.data, a.shape)
        b.grad += _unbroadcast(out.grad * a.data, b.shape)

    out._backward = bw
    return out


def t_matmul(a, b):
    out = Tensor(a.data @ b.data, (a, b))

    def bw():
        a.grad += out.grad @ b.data.T
        b.grad += a.data.T @ out.grad

    out._backward = bw
    return out


def t_relu(a):
    out = Tensor(np.maximum(a.data, 0), (a,))

    def bw():
        a.grad += out.grad * (a.data > 0)

    out._backward = bw
    return out


def t_sigmoid(a):
    s = 1.0 / (1.0 + np.exp(-np.clip(a.data, -30, 30)))
    out = Tensor(s, (a,))

    def bw():
        a.grad += out.grad * s * (1 - s)

    out._backward = bw
    return out


def t_tanh(a):
    t = np.tanh(a.data)
    out = Tensor(t, (a,))

    def bw():
        a.grad += out.grad * (1 - t * t)

    out._backward = bw
    return out


def t_reshape(a, shape):
    out = Tensor(a.data.reshape(shape), (a,))

    def bw():
        a.grad += out.grad.reshape(a.shape)

    out._backward = bw
    return out


def t_transpose(a, axes):
    out = Tensor(np.transpose(a.data, axes), (a,))
    inv = np.argsort(axes)

    def bw():
        a.grad += np.transpose(out.grad, inv)

    out._backward = bw
    return out


def t_concat(ts, axis):
    out = Tensor(np.concatenate([t.data for t in ts], axis=axis), tuple(ts))
    sizes = [t.shape[axis] for t in ts]

    def bw():
        start = 0
        for t, size in zip(ts, sizes):
            sl = [slice(None)] * out.data.ndim
            sl[axis] = slice(start, start + size)
            t.grad += out.grad[tuple(sl)]
            start += size

    out._backward = bw
    return out


def t_conv2d(x, w, b, pad=1):
    """x: (N,Cin,H,W), w: (Cout,Cin,kh,kw), stride 1.
    Direct shift-and-matmul per kernel offset (faster in NumPy than
    im2col for these small channel counts)."""
    n, cin, h, wd = x.shape
    cout, _, kh, kw = w.shape
    xp = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_data = np.zeros((n, h, wd, cout), np.float32)
    slices = {}
    for i in range(kh):
        for j in range(kw):
            sl = xp[:, :, i:i + h, j:j + wd]              # (N,Cin,H,W)
            sl2 = np.transpose(sl, (0, 2, 3, 1)).reshape(n * h * wd, cin)
            slices[(i, j)] = sl2
            out_data += (sl2 @ w.data[:, :, i, j].T).reshape(n, h, wd, cout)
    out_data += b.data
    out = Tensor(np.transpose(out_data, (0, 3, 1, 2)), (x, w, b))

    def bw():
        g = np.transpose(out.grad, (0, 2, 3, 1))          # (N,H,W,Cout)
        b.grad += g.sum(axis=(0, 1, 2))
        g2 = g.reshape(n * h * wd, cout)
        gxp = np.zeros_like(xp)
        for i in range(kh):
            for j in range(kw):
                w.grad[:, :, i, j] += (slices[(i, j)].T @ g2).T
                gx = (g2 @ w.data[:, :, i, j]).reshape(n, h, wd, cin)
                gxp[:, :, i:i + h, j:j + wd] += np.transpose(
                    gx, (0, 3, 1, 2))
        x.grad += gxp[:, :, pad:pad + h, pad:pad + wd] if pad else gxp

    out._backward = bw
    return out


def t_maxpool(x, ph, pw):
    n, c, h, w = x.shape
    assert h % ph == 0 and w % pw == 0, (x.shape, ph, pw)
    xr = x.data.reshape(n, c, h // ph, ph, w // pw, pw)
    out_data = xr.max(axis=(3, 5))
    out = Tensor(out_data, (x,))

    def bw():
        mask = (xr == out_data[:, :, :, None, :, None])
        # split gradient evenly among ties (rare with float inputs)
        counts = mask.sum(axis=(3, 5), keepdims=True)
        g = mask * (out.grad[:, :, :, None, :, None] / counts)
        x.grad += g.reshape(x.shape)

    out._backward = bw
    return out


# ------------------------------------------------------------------- model --
def _init(rng, *shape):
    fan_in = shape[0] if len(shape) == 2 else int(np.prod(shape[1:]))
    return Tensor(rng.normal(0, np.sqrt(2.0 / fan_in), shape)
                  .astype(np.float32))


class CRNN:
    def __init__(self, n_classes, seed=0, channels=(16, 32, 48),
                 proj=PROJ, hidden=HIDDEN):
        rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.class_indices = None
        self.channels = tuple(int(c) for c in channels)
        self.proj = int(proj)
        self.hidden = int(hidden)
        c1, c2, c3 = self.channels
        self.p = {}
        p = self.p
        p["conv1_w"] = _init(rng, c1, 1, 3, 3)
        p["conv1_b"] = Tensor(np.zeros(c1, np.float32))
        p["conv2_w"] = _init(rng, c2, c1, 3, 3)
        p["conv2_b"] = Tensor(np.zeros(c2, np.float32))
        p["conv3_w"] = _init(rng, c3, c2, 3, 3)
        p["conv3_b"] = Tensor(np.zeros(c3, np.float32))
        p["proj_w"] = _init(rng, c3 * 4, self.proj)
        p["proj_b"] = Tensor(np.zeros(self.proj, np.float32))
        for direction in ("f", "b"):
            for gate in ("z", "r", "n"):
                p[f"gru{direction}_{gate}_wx"] = _init(
                    rng, self.proj, self.hidden)
                p[f"gru{direction}_{gate}_wh"] = _init(
                    rng, self.hidden, self.hidden)
                p[f"gru{direction}_{gate}_b"] = Tensor(
                    np.zeros(self.hidden, np.float32))
            # forget-gate bias helps long lines early in training
            p[f"gru{direction}_z_b"].data[:] = 1.0
        p["out_w"] = _init(rng, 2 * self.hidden, n_classes + 1)
        p["out_b"] = Tensor(np.zeros(n_classes + 1, np.float32))
        # blank starts likely: CTC converges faster and avoids garbage
        p["out_b"].data[-1] = 3.0  # blank-dominant start: CTC converges far faster
        p["out_w"].data *= 0.1

    def params(self):
        return list(self.p.values())

    def zero_grad(self):
        for t in self.p.values():
            t.grad[:] = 0

    def _gru(self, x, direction):
        """x: (N,T,PROJ) Tensor -> list of (N,HIDDEN), one per time step.
        Input projections for all steps are computed in one matmul."""
        p = self.p
        n, t_steps, _ = x.shape
        x_flat = t_reshape(x, (n * t_steps, self.proj))
        gate_in = {}
        for gate in ("z", "r", "n"):
            gi = t_add(t_matmul(x_flat, p[f"gru{direction}_{gate}_wx"]),
                       p[f"gru{direction}_{gate}_b"])
            gate_in[gate] = t_reshape(gi, (n, t_steps, self.hidden))
        h = Tensor(np.zeros((n, self.hidden), np.float32))
        outs = []
        order = range(t_steps) if direction == "f" else range(
            t_steps - 1, -1, -1)
        neg_one = Tensor(np.array([-1.0], np.float32))
        one = Tensor(np.array([1.0], np.float32))
        for t in order:
            z = t_sigmoid(t_add(
                _slice_time(gate_in["z"], t),
                t_matmul(h, p[f"gru{direction}_z_wh"])))
            r = t_sigmoid(t_add(
                _slice_time(gate_in["r"], t),
                t_matmul(h, p[f"gru{direction}_r_wh"])))
            nn = t_tanh(t_add(
                _slice_time(gate_in["n"], t),
                t_matmul(t_mul(r, h), p[f"gru{direction}_n_wh"])))
            # h = (1-z)*nn + z*h  ==  nn + z*(h-nn)
            h = t_add(nn, t_mul(z, t_add(h, t_mul(neg_one, nn))))
            outs.append(h)
        return outs if direction == "f" else outs[::-1]

    def forward(self, images):
        """images: (N,32,W) float32 ink=1, W multiple of 4.
        Returns logits Tensor (N,T,n_classes+1), T = W/8."""
        p = self.p
        x = Tensor(images[:, None, :, :].astype(np.float32))
        x = t_maxpool(t_relu(t_conv2d(x, p["conv1_w"], p["conv1_b"])), 2, 2)
        x = t_maxpool(t_relu(t_conv2d(x, p["conv2_w"], p["conv2_b"])), 2, 2)
        x = t_maxpool(t_relu(t_conv2d(x, p["conv3_w"], p["conv3_b"])), 2, 2)
        n, c, h, t_steps = x.shape
        x = t_reshape(x, (n, c * h, t_steps))
        x = t_transpose(x, (0, 2, 1))                    # (N,T,256)
        x = t_reshape(x, (n * t_steps, c * h))
        x = t_relu(t_add(t_matmul(x, p["proj_w"]), p["proj_b"]))
        x = t_reshape(x, (n, t_steps, self.proj))
        hf = self._gru(x, "f")
        hb = self._gru(x, "b")
        hs = [t_concat([hf[t], hb[t]], axis=1) for t in range(t_steps)]
        h_all = t_concat(hs, axis=0)                     # (T*N, 192)
        logits = t_add(t_matmul(h_all, p["out_w"]), p["out_b"])
        logits = t_reshape(logits, (t_steps, n, self.n_classes + 1))
        logits = t_transpose(logits, (1, 0, 2))          # (N,T,C+1)
        return logits

    def save(self, path):
        extra = {}
        if getattr(self, "class_indices", None) is not None:
            extra["class_indices"] = np.array(self.class_indices,
                                              dtype=np.int64)
        np.savez_compressed(
            path, n_classes=np.int64(self.n_classes),
            channels=np.array(self.channels, dtype=np.int64),
            proj=np.int64(self.proj), hidden=np.int64(self.hidden),
            **extra,
            **{k: v.data for k, v in self.p.items()})

    @classmethod
    def load(cls, path):
        data = np.load(path)
        if "channels" in data:
            model = cls(int(data["n_classes"]),
                        channels=tuple(int(c) for c in data["channels"]),
                        proj=int(data["proj"]), hidden=int(data["hidden"]))
        else:  # v8 weights: default widths
            model = cls(int(data["n_classes"]))
        model.class_indices = (data["class_indices"].tolist()
                               if "class_indices" in data else None)
        for k in model.p:
            model.p[k].data = data[k].astype(np.float32)
            model.p[k].grad = np.zeros_like(model.p[k].data)
        return model


def _slice_time(x, t):
    """x: (N,T,D) -> (N,D) at time t, with gradient."""
    out = Tensor(np.ascontiguousarray(x.data[:, t, :]), (x,))

    def bw():
        x.grad[:, t, :] += out.grad

    out._backward = bw
    return out


# --------------------------------------------------------------------- CTC --
def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


def ctc_loss_and_grad(logits, targets_list, input_lengths=None):
    """logits: (N,T,C+1) float32, blank = C.  targets: list of lists.
    Batched forward-backward.  Returns (mean loss, dlogits)."""
    n, t_steps, c1 = logits.shape
    blank = c1 - 1
    shifted = logits - logits.max(axis=2, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
    probs = np.exp(logp)
    if input_lengths is None:
        input_lengths = np.full(n, t_steps)
    input_lengths = np.asarray(input_lengths)
    exts = []
    for target in targets_list:
        ext = [blank]
        for y in target:
            ext += [int(y), blank]
        exts.append(ext)
    s_lens = np.array([len(e) for e in exts])
    s_max = int(s_lens.max())
    ext = np.full((n, s_max), blank, dtype=np.int64)
    for i, e in enumerate(exts):
        ext[i, :len(e)] = e
    emit = np.take_along_axis(logp, ext[:, None, :], axis=2)  # (N,T,S)
    neg = -1e9
    can_skip = np.zeros((n, s_max), bool)
    if s_max > 2:
        can_skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    # states beyond each sample's s_len stay at neg via emit masking
    state_ok = np.arange(s_max)[None, :] < s_lens[:, None]
    emit = np.where(state_ok[:, None, :], emit, neg)
    alpha = np.full((n, t_steps, s_max), neg)
    alpha[:, 0, 0] = emit[:, 0, 0]
    if s_max > 1:
        alpha[:, 0, 1] = np.where(s_lens > 1, emit[:, 0, 1], neg)
    for t in range(1, t_steps):
        prev = alpha[:, t - 1]
        cand1 = np.concatenate(
            [np.full((n, 1), neg), prev[:, :-1]], axis=1)
        cand2 = np.concatenate(
            [np.full((n, 2), neg), prev[:, :-2]], axis=1) \
            if s_max > 2 else np.full((n, s_max), neg)
        cand2 = np.where(can_skip, cand2, neg)
        alpha[:, t] = emit[:, t] + _logsumexp(
            np.stack([prev, cand1, cand2]), axis=0)
    # loglik at each sample's last time / last two states
    rows = np.arange(n)
    last_t = input_lengths - 1
    a_last = alpha[rows, last_t]                       # (N,S)
    end1 = a_last[rows, s_lens - 1]
    end2 = np.where(s_lens > 1, a_last[rows, np.maximum(s_lens - 2, 0)], neg)
    loglik = _logsumexp(np.stack([end1, end2]), axis=0)  # (N,)
    beta = np.full((n, t_steps, s_max), neg)
    beta[rows, last_t, s_lens - 1] = 0.0
    has2 = s_lens > 1
    beta[rows[has2], last_t[has2], s_lens[has2] - 2] = 0.0
    can_skip_from = np.zeros_like(can_skip)
    if s_max > 2:
        can_skip_from[:, :-2] = can_skip[:, 2:]
    for t in range(t_steps - 2, -1, -1):
        nxt = beta[:, t + 1] + emit[:, t + 1]
        cand1 = np.concatenate(
            [nxt[:, 1:], np.full((n, 1), neg)], axis=1)
        cand2 = np.concatenate(
            [nxt[:, 2:], np.full((n, 2), neg)], axis=1) \
            if s_max > 2 else np.full((n, s_max), neg)
        cand2 = np.where(can_skip_from, cand2, neg)
        computed = _logsumexp(np.stack([nxt, cand1, cand2]), axis=0)
        # keep the initialised beta at/after each sample's last time step
        beta[:, t] = np.where((t < last_t)[:, None], computed, beta[:, t])
    log_post = alpha + beta - loglik[:, None, None]
    post = np.exp(np.clip(log_post, -60, 0))
    post = np.where(state_ok[:, None, :], post, 0.0)
    time_ok = np.arange(t_steps)[None, :] < input_lengths[:, None]
    post = np.where(time_ok[:, :, None], post, 0.0)
    occ = np.zeros((n, t_steps, c1))
    nn_idx, tt_idx = np.meshgrid(np.arange(n), np.arange(t_steps),
                                 indexing="ij")
    np.add.at(occ, (nn_idx[:, :, None], tt_idx[:, :, None],
                    ext[:, None, :]), post)
    dlogits = (probs - occ) / n
    dlogits = np.where(time_ok[:, :, None], dlogits, 0.0)
    return float(-loglik.mean()), dlogits.astype(np.float32)


def ctc_greedy_decode(logits):
    """logits: (T,C+1) -> (ids, mean prob of emitted syllables)."""
    blank = logits.shape[1] - 1
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    best = probs.argmax(axis=1)
    ids, conf = [], []
    prev = -1
    for t, cls in enumerate(best):
        if cls != blank and cls != prev:
            ids.append(int(cls))
            conf.append(float(probs[t, cls]))
        prev = cls
    return ids, (float(np.mean(conf)) if conf else 0.0), conf


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-5):
        self.params = params
        self.lr, self.betas, self.eps = lr, betas, eps
        self.wd = weight_decay
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.step_count = 0

    def step(self, grad_clip=5.0):
        self.step_count += 1
        norm = np.sqrt(sum(float((p.grad ** 2).sum())
                           for p in self.params))
        scale = grad_clip / norm if norm > grad_clip else 1.0
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            g = p.grad * scale + self.wd * p.data
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1 ** self.step_count)
            v_hat = self.v[i] / (1 - b2 ** self.step_count)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def ctc_beam_decode(logits, beam_width=24, lm_log_prob=None, lm_weight=0.0,
                    class_indices=None):
    """Prefix beam search.  lm_log_prob(prev_global_id, cur_global_id)
    is added (times lm_weight) when a syllable is first emitted.
    Returns (subset ids, mean emitted prob approx, confs)."""
    blank = logits.shape[1] - 1
    shifted = logits - logits.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    # beam: prefix tuple -> [log p(blank-ending), log p(nonblank-ending)]
    beams = {(): [0.0, -1e30]}
    for t in range(logits.shape[0]):
        new_beams = {}

        def add(prefix, which, value):
            entry = new_beams.setdefault(prefix, [-1e30, -1e30])
            entry[which] = np.logaddexp(entry[which], value)

        # only expand plausible classes per step for speed
        top = np.argsort(logp[t])[::-1][:12]
        for prefix, (p_blank, p_nonblank) in beams.items():
            total = np.logaddexp(p_blank, p_nonblank)
            add(prefix, 0, total + logp[t, blank])
            last = prefix[-1] if prefix else None
            for cls in top:
                if cls == blank:
                    continue
                cls = int(cls)
                if cls == last:
                    # repeat: nonblank-ending path collapses, blank path
                    # starts a new syllable
                    add(prefix, 1, p_nonblank + logp[t, cls])
                    new_prefix = prefix + (cls,)
                    value = p_blank + logp[t, cls]
                else:
                    new_prefix = prefix + (cls,)
                    value = total + logp[t, cls]
                if lm_log_prob is not None and lm_weight:
                    prev_global = None
                    if prefix:
                        prev_global = (class_indices[prefix[-1]]
                                       if class_indices else prefix[-1])
                    cur_global = (class_indices[cls]
                                  if class_indices else cls)
                    value = value + lm_weight * lm_log_prob(prev_global,
                                                            cur_global)
                add(new_prefix, 1, value)
        beams = dict(sorted(
            new_beams.items(),
            key=lambda kv: -np.logaddexp(kv[1][0], kv[1][1]))[:beam_width])
    best = max(beams.items(),
               key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]))[0]
    # approximate per-syllable confidence from greedy alignment probs
    probs = np.exp(logp)
    confs = []
    for cls in best:
        confs.append(float(probs[:, cls].max()))
    return list(best), (float(np.mean(confs)) if confs else 0.0), confs
