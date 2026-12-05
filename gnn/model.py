"""A small GraphSAGE network in pure NumPy (no PyTorch needed, runs on any free CPU).

For every company (node) and day the input is a feature vector. Two GraphSAGE layers mix a node's own features with the
MEAN of its neighbours' features, then a linear head predicts the node's next-month log return:
    H1 = ReLU(X W1s + (A X) W1n + b1),   H2 = ReLU(H1 W2s + (A H1) W2n + b2),   y = H2 w + c
A is the row-normalised adjacency matrix. Training uses mini-batch Adam, dropout, L2 weight decay and early stopping.
"""
import numpy as np

W_KEYS = ("W1s", "W1n", "W2s", "W2n", "wo")


class GraphSAGE:
    def __init__(self, in_dim, hidden=16, dropout=0.2, seed=0):
        rng = np.random.default_rng(seed)
        he = lambda fan_in, shape: rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)
        self.dropout = dropout
        self.p = {"W1s": he(in_dim, (in_dim, hidden)), "W1n": he(in_dim, (in_dim, hidden)), "b1": np.zeros(hidden),
                  "W2s": he(hidden, (hidden, hidden)), "W2n": he(hidden, (hidden, hidden)), "b2": np.zeros(hidden),
                  "wo": he(hidden, (hidden,)) * 0.5, "bo": np.zeros(1)}

    def forward(self, X, A, train=False, rng=None):
        p = self.p
        AX = np.einsum("ij,sjf->sif", A, X)
        Z1 = X @ p["W1s"] + AX @ p["W1n"] + p["b1"]; H1 = np.maximum(Z1, 0)
        m1 = (rng.random(H1.shape) >= self.dropout) / (1 - self.dropout) if train and self.dropout > 0 else None
        H1d = H1 * m1 if m1 is not None else H1
        AH = np.einsum("ij,sjh->sih", A, H1d)
        Z2 = H1d @ p["W2s"] + AH @ p["W2n"] + p["b2"]; H2 = np.maximum(Z2, 0)
        m2 = (rng.random(H2.shape) >= self.dropout) / (1 - self.dropout) if train and self.dropout > 0 else None
        H2d = H2 * m2 if m2 is not None else H2
        return H2d @ p["wo"] + p["bo"][0], (X, AX, Z1, H1d, m1, AH, Z2, H2d, m2)

    def backward(self, cache, A, dy):
        X, AX, Z1, H1d, m1, AH, Z2, H2d, m2 = cache; p = self.p; g = {}
        g["wo"] = np.einsum("snh,sn->h", H2d, dy); g["bo"] = np.array([dy.sum()])
        dH2 = dy[..., None] * p["wo"]
        if m2 is not None: dH2 = dH2 * m2
        dZ2 = dH2 * (Z2 > 0)
        g["W2s"] = np.einsum("snh,sno->ho", H1d, dZ2); g["W2n"] = np.einsum("snh,sno->ho", AH, dZ2); g["b2"] = dZ2.sum(axis=(0, 1))
        dH1 = dZ2 @ p["W2s"].T + np.einsum("ij,sjh->sih", A.T, dZ2 @ p["W2n"].T)
        if m1 is not None: dH1 = dH1 * m1
        dZ1 = dH1 * (Z1 > 0)
        g["W1s"] = np.einsum("snf,snh->fh", X, dZ1); g["W1n"] = np.einsum("snf,snh->fh", AX, dZ1); g["b1"] = dZ1.sum(axis=(0, 1))
        return g

    def predict(self, X, A):
        return self.forward(X, A, train=False)[0]

    def mse(self, X, y, A):
        return float(np.mean((self.predict(X, A) - y) ** 2))

    def fit(self, Xtr, ytr, A, Xva=None, yva=None, epochs=150, patience=15, batch=64, lr=0.01, wd=1e-4, seed=0):
        """Chronological split is done by the caller (train rows before validation rows). Shuffling inside the training rows is
        harmless. Returns training information; the best-validation weights are restored (early stopping)."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}; v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, best_ep, bad, hist, t = np.inf, None, 0, 0, [], 0
        for ep in range(1, epochs + 1):
            perm, losses = rng.permutation(len(Xtr)), []
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                y, cache = self.forward(Xtr[idx], A, True, rng)
                err = y - ytr[idx]; losses.append(float(np.mean(err ** 2)))
                g = self.backward(cache, A, 2 * err / err.size); t += 1
                for k in self.p:
                    gk = g[k] + (wd * self.p[k] if k in W_KEYS else 0)
                    m[k] = 0.9 * m[k] + 0.1 * gk; v2[k] = 0.999 * v2[k] + 0.001 * gk ** 2
                    self.p[k] = self.p[k] - lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            va = self.mse(Xva, yva, A) if Xva is not None and len(Xva) else float(np.mean(losses))
            hist.append((ep, float(np.mean(losses)), va))
            if va < best - 1e-6:
                best, best_p, best_ep, bad = va, {k: v.copy() for k, v in self.p.items()}, ep, 0
            else:
                bad += 1
                if Xva is not None and len(Xva) and bad >= patience:
                    break
        if best_p is not None and Xva is not None and len(Xva):
            self.p = best_p
        return {"epochs_run": len(hist), "best_epoch": best_ep, "train_mse": hist[best_ep - 1][1] if best_ep else None,
                "val_mse": best if best < np.inf else None, "history": hist}
