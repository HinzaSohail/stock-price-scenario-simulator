"""Sliding-window sequences for the LSTM, built from the existing daily data (no separate dataset).

Every window of `seq_len` trading days ending at day t is described only with information known at day t:
  open_rel, high_rel, low_rel, close_rel  = ln(price_s / close_t)   (scale-free; the last close is 0)
  volume_z                                = standardised ln(1+volume) inside the window (zeros if volume is unreliable)
  log_return, volatility_20d              = daily log return and 20-day annualised volatility (from services.features)
Target: ln(close_{t+h} / close_t), the log return over the next h trading days (h = 21 means next month, as in the GNN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from gnn.dataset import HORIZON                      # one definition of "next month" for the whole project (21 trading days)

SEQ_LEN = 60
FEATURES = ["open_rel", "high_rel", "low_rel", "close_rel", "volume_z", "log_return", "volatility_20d"]
MIN_ROWS = 400                                         # sequence (60) + volatility warm-up (20) + horizon + enough rows to split
VOL_WARMUP = 20


def volume_usable(volume: pd.Series, share: float = 0.8) -> bool:
    """Volume is used only if at least `share` of the days have a positive volume (otherwise it would only add noise)."""
    v = pd.to_numeric(volume, errors="coerce")
    return bool((v.notna() & (v > 0)).mean() >= share)


def build_sequences(df: pd.DataFrame, horizon: int = HORIZON, seq_len: int = SEQ_LEN, with_target: bool = True) -> dict:
    """df: output of services.features.load_company (sorted by date, with LogReturn and Volatility columns).
    Returns X (n, seq_len, F), y (n,), t_idx (row index of the last day of each window), close_t, dates and a flag list of notes."""
    notes = []
    O, H, L, C = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
    O = np.where(np.isfinite(O), O, C)
    H = np.where(np.isfinite(H), H, np.maximum(O, C)); L = np.where(np.isfinite(L), L, np.minimum(O, C))
    if not np.isfinite(df["High"].to_numpy(float)).any():
        notes.append("High/Low are not available for this stock: candle bodies (Open/Close) are used instead.")
    lc = np.log(C)
    use_vol = volume_usable(df["Volume"])
    if not use_vol:
        notes.append("Volume is missing or unreliable for this stock: the volume feature is set to zero (not invented).")
    logv = np.log1p(np.clip(np.nan_to_num(df["Volume"].to_numpy(float), nan=0.0), 0, None))
    win = lambda a: sliding_window_view(a, seq_len)             # (N - seq_len + 1, seq_len); window k ends at row k + seq_len - 1
    close_end = lc[seq_len - 1:][:, None]
    F = [win(np.log(O)) - close_end, win(np.log(H)) - close_end, win(np.log(L)) - close_end, win(lc) - close_end]
    if use_vol:
        wv = win(logv); F.append((wv - wv.mean(1, keepdims=True)) / np.maximum(wv.std(1, keepdims=True), 1e-6))
    else:
        F.append(np.zeros_like(F[0]))
    F += [win(df["LogReturn"].to_numpy(float)), win(df["Volatility"].to_numpy(float))]
    X = np.stack(F, axis=2)                                       # (N - seq_len + 1, seq_len, 7)
    t_idx = np.arange(seq_len - 1, len(df))
    ok = np.isfinite(X).all(axis=(1, 2))
    y = np.full(len(t_idx), np.nan)
    if with_target and len(df) > horizon:
        y[: len(df) - horizon - (seq_len - 1)] = (lc[horizon:] - lc[:-horizon])[seq_len - 1:]
    last = None
    if ok[-1]:
        last = X[-1]
    keep = ok & np.isfinite(y) if with_target else ok
    return {"X": X[keep], "y": y[keep], "t_idx": t_idx[keep], "close_t": C[t_idx[keep]], "dates": df["Date"].to_numpy()[t_idx[keep]],
            "last_X": last, "last_t": int(t_idx[-1]) if ok[-1] else None, "notes": notes, "volume_used": use_vol}


def chrono_split(t_idx: np.ndarray, horizon: int, fracs=(0.70, 0.15)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological train / validation / test positions with an EMBARGO: a row whose target window (t, t+h] reaches into the next
    segment is dropped, so no label information crosses the boundaries (no leakage). Nothing is shuffled."""
    n = len(t_idx); a, b = int(n * fracs[0]), int(n * (fracs[0] + fracs[1]))
    tr, va, te = np.arange(0, a), np.arange(a, b), np.arange(b, n)
    tr = tr[t_idx[tr] + horizon < t_idx[va[0]]]
    va = va[t_idx[va] + horizon < t_idx[te[0]]]
    return tr, va, te


class SeqScaler:
    """Per-feature standardisation fitted ONLY on training sequences (plus target scaling)."""

    def fit(self, X, y):
        flat = X.reshape(-1, X.shape[2])
        self.mu, self.sd = flat.mean(0), np.maximum(flat.std(0), 1e-6)
        self.y_mu, self.y_sd = float(np.mean(y)), float(max(np.std(y), 1e-6))
        return self

    def x(self, X):
        return np.clip((X - self.mu) / self.sd, -6, 6)

    def y(self, y):
        return (np.asarray(y) - self.y_mu) / self.y_sd

    def inv_y(self, z):
        return np.asarray(z) * self.y_sd + self.y_mu

    def state(self):
        return {"sc_mu": self.mu, "sc_sd": self.sd, "sc_y": np.array([self.y_mu, self.y_sd])}

    @classmethod
    def from_state(cls, st):
        s = cls(); s.mu, s.sd = np.asarray(st["sc_mu"]), np.asarray(st["sc_sd"]); s.y_mu, s.y_sd = (float(v) for v in st["sc_y"]); return s
