"""A small 2-layer LSTM regressor written in NumPy (forward pass, back-propagation through time, Adam, early stopping).

    input (B, T, F) -> LSTM(hidden1) -> dropout -> LSTM(hidden2) -> last time step -> Dense(1) -> predicted (scaled) return

Why NumPy: the app runs on a small free CPU instance. TensorFlow/PyTorch need hundreds of MB of RAM just to import; this model
has about 8,000 parameters and trains in seconds to a minute. The gradients are verified against numerical gradients in tests/test_lstm.py.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))                 # numerically stable


def _lstm_forward(x, W, b, H):
    """x: (B, T, D). Returns all hidden states (B, T, H) and the cache needed for back-propagation."""
    B, T, D = x.shape
    h = np.zeros((B, H), x.dtype); c = np.zeros((B, H), x.dtype)
    hs = np.empty((B, T, H), x.dtype); cache = []
    for t in range(T):
        xt = np.concatenate([x[:, t], h], axis=1)           # (B, D+H)
        z = xt @ W + b                                       # gates: input, forget, candidate, output
        i, f, g, o = _sigmoid(z[:, :H]), _sigmoid(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), _sigmoid(z[:, 3 * H:])
        c_new = f * c + i * g
        tc = np.tanh(c_new)
        h = o * tc
        cache.append((xt, i, f, g, o, c, tc))
        c = c_new; hs[:, t] = h
    return hs, cache


def _lstm_backward(dhs, cache, W, H, D):
    """Back-propagation through time. dhs: gradient w.r.t. every hidden state (B, T, H)."""
    B, T, _ = dhs.shape
    dW = np.zeros_like(W); db = np.zeros(4 * H, W.dtype); dx = np.empty((B, T, D), W.dtype)
    dh_next = np.zeros((B, H), W.dtype); dc_next = np.zeros((B, H), W.dtype)
    for t in range(T - 1, -1, -1):
        xt, i, f, g, o, c_prev, tc = cache[t]
        dh = dhs[:, t] + dh_next
        do = dh * tc
        dc = dh * o * (1 - tc ** 2) + dc_next
        dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f), dc * i * (1 - g ** 2), do * o * (1 - o)], axis=1)
        dc_next = dc * f
        dW += xt.T @ dz; db += dz.sum(0)
        dxt = dz @ W.T
        dx[:, t] = dxt[:, :D]; dh_next = dxt[:, D:]
    return dx, dW, db


class LSTMRegressor:
    def __init__(self, n_features: int, hidden1: int = 32, hidden2: int = 16, dropout: float = 0.2, seed: int = 0, dtype=np.float64):
        self.F, self.H1, self.H2, self.p, self.dtype = n_features, hidden1, hidden2, dropout, dtype
        rng = np.random.default_rng(seed)
        glorot = lambda fi, fo: rng.uniform(-1, 1, (fi, fo)) * np.sqrt(6.0 / (fi + fo))
        self.P = {"W1": glorot(self.F + hidden1, 4 * hidden1), "b1": np.zeros(4 * hidden1),
                  "W2": glorot(hidden1 + hidden2, 4 * hidden2), "b2": np.zeros(4 * hidden2),
                  "Wd": glorot(hidden2, 1), "bd": np.zeros(1)}
        self.P["b1"][hidden1:2 * hidden1] = 1.0              # forget-gate bias 1: the cell remembers by default
        self.P["b2"][hidden2:2 * hidden2] = 1.0
        self.P = {k: v.astype(dtype) for k, v in self.P.items()}

    # ---------------- forward / backward ----------------
    def _forward(self, X, rng: Optional[np.random.Generator] = None):
        P = self.P
        hs1, c1 = _lstm_forward(X, P["W1"], P["b1"], self.H1)
        mask = None
        if rng is not None and self.p > 0:                  # inverted dropout between the two LSTM layers (training only)
            mask = (rng.random(hs1.shape) >= self.p).astype(self.dtype) / (1.0 - self.p)
            x2 = hs1 * mask
        else:
            x2 = hs1
        hs2, c2 = _lstm_forward(x2, P["W2"], P["b2"], self.H2)
        last = hs2[:, -1]
        y = (last @ P["Wd"] + P["bd"])[:, 0]
        return y, (c1, mask, c2, last, hs2.shape)

    def _backward(self, dy, cache):
        P = self.P; c1, mask, c2, last, shp = cache
        G = {"Wd": last.T @ dy[:, None], "bd": dy.sum(keepdims=True)}
        dhs2 = np.zeros(shp, self.dtype); dhs2[:, -1] = dy[:, None] @ P["Wd"].T
        dx2, G["W2"], G["b2"] = _lstm_backward(dhs2, c2, P["W2"], self.H2, self.H1)
        dhs1 = dx2 * mask if mask is not None else dx2
        _, G["W1"], G["b1"] = _lstm_backward(dhs1, c1, P["W1"], self.H1, self.F)
        return G

    def loss_and_grads(self, X, y, delta: Optional[float] = None, rng=None):
        """0.5*e^2 (mean squared error) or Huber loss (delta) averaged over the batch, and its gradients."""
        pred, cache = self._forward(X, rng)
        e = pred - y
        if delta is None:
            loss = 0.5 * np.mean(e ** 2); dy = e / len(y)
        else:
            a = np.abs(e); loss = np.mean(np.where(a <= delta, 0.5 * e ** 2, delta * (a - 0.5 * delta))); dy = np.clip(e, -delta, delta) / len(y)
        return float(loss), self._backward(dy, cache)

    def predict(self, X, batch: int = 256):
        X = np.asarray(X, self.dtype)
        return np.concatenate([self._forward(X[i:i + batch])[0] for i in range(0, len(X), batch)]) if len(X) else np.zeros(0)

    def eval_loss(self, X, y, delta=None):
        e = self.predict(X) - y
        if delta is None:
            return float(0.5 * np.mean(e ** 2))
        a = np.abs(e); return float(np.mean(np.where(a <= delta, 0.5 * e ** 2, delta * (a - 0.5 * delta))))

    # ---------------- training ----------------
    def fit(self, Xtr, ytr, Xva=None, yva=None, epochs: int = 30, batch_size: int = 32, lr: float = 3e-3, clip: float = 1.0,
            weight_decay: float = 1e-4, patience: int = 6, delta: Optional[float] = 1.5, seed: int = 0, max_seconds: Optional[float] = None,
            on_epoch: Optional[Callable[[int, float, Optional[float]], None]] = None):
        """Mini-batch Adam with gradient clipping and early stopping on the validation loss (best weights are restored)."""
        rng = np.random.default_rng(seed); Xtr = np.asarray(Xtr, self.dtype); ytr = np.asarray(ytr, self.dtype)
        m = {k: np.zeros_like(v) for k, v in self.P.items()}; v2 = {k: np.zeros_like(v) for k, v in self.P.items()}
        step, best, best_P, bad, hist, t0 = 0, np.inf, None, 0, {"train": [], "val": []}, time.time()
        for ep in range(1, epochs + 1):
            order = rng.permutation(len(Xtr)); tot = 0.0
            for s in range(0, len(Xtr), batch_size):
                idx = order[s:s + batch_size]
                loss, G = self.loss_and_grads(Xtr[idx], ytr[idx], delta, rng); tot += loss * len(idx)
                for k in ("W1", "W2", "Wd"):
                    G[k] = G[k] + weight_decay * self.P[k]
                gn = np.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
                sc = min(1.0, clip / (gn + 1e-12))
                step += 1
                for k, g in G.items():
                    g = g * sc; m[k] = 0.9 * m[k] + 0.1 * g; v2[k] = 0.999 * v2[k] + 0.001 * g * g
                    self.P[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
            tr = tot / len(Xtr); hist["train"].append(tr)
            va = self.eval_loss(Xva, np.asarray(yva, self.dtype), delta) if Xva is not None and len(Xva) else None
            hist["val"].append(va)
            if on_epoch:
                on_epoch(ep, tr, va)
            if va is not None:
                if va < best - 1e-5:
                    best, bad, best_P = va, 0, {k: v.copy() for k, v in self.P.items()}
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if max_seconds and time.time() - t0 > max_seconds:           # hard time budget for small servers
                break
        if best_P is not None:
            self.P = best_P
        vals = [x for x in hist["val"] if x is not None]
        hist["best_epoch"] = int(np.argmin(vals)) + 1 if vals else len(hist["train"]); hist["epochs_run"] = len(hist["train"])
        hist["seconds"] = round(time.time() - t0, 2)
        return hist

    # ---------------- persistence ----------------
    def n_params(self) -> int:
        return int(sum(v.size for v in self.P.values()))

    def state(self) -> dict:
        return {**{f"P_{k}": v for k, v in self.P.items()}, "cfg": np.array([self.F, self.H1, self.H2, self.p])}

    @classmethod
    def from_state(cls, st) -> "LSTMRegressor":
        F, H1, H2, p = st["cfg"]
        mdl = cls(int(F), int(H1), int(H2), float(p), dtype=np.float64)
        mdl.P = {k[2:]: np.asarray(st[k], np.float64) for k in st.files if k.startswith("P_")} if hasattr(st, "files") else {k[2:]: v for k, v in st.items() if k.startswith("P_")}
        return mdl
