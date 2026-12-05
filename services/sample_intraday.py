"""SAMPLE intraday ticks, so the 1m-4h features can be tested when the market is closed.

These are ARTIFICIAL: for each of the last sessions of the SAMPLE daily data, a Brownian bridge is drawn from that day's
Open to its Close, kept inside the day's High/Low, with a U-shaped volume profile. Never real market data.
"""
import numpy as np
import pandas as pd

from . import bars as B

LABEL = "SAMPLE DATA: synthetic intraday ticks generated from the sample daily bars (not real market data)"


def sample_ticks(df, sessions=20, step_seconds=30, seed=7):
    n = B.SESSION_MINUTES * 60 // step_seconds
    t = np.arange(n + 1) / n
    ts_all, px_all, vol_all = [], [], []
    for _, r in df.tail(sessions).iterrows():
        rng = np.random.default_rng(seed + int(r["Date"].strftime("%Y%m%d")))
        w = np.cumsum(rng.standard_normal(n + 1))
        w = w - t * w[-1]                                            # Brownian bridge (0 at both ends)
        span = max(float(r["High"] - r["Low"]), 1e-6)
        path = r["Open"] + (r["Close"] - r["Open"]) * t + span * 0.6 / np.sqrt(n) * w
        path = np.clip(path, r["Low"], r["High"])
        path[0], path[-1] = r["Open"], r["Close"]
        start = int(pd.Timestamp(r["Date"]).normalize().timestamp()) + (B.SESSION_OPEN_MIN - 5 * 60) * 60   # 09:30 PKT as UTC epoch
        weights = 1 + 3 * (2 * t - 1) ** 2
        vol = float(r["Volume"]) if pd.notna(r["Volume"]) else 1000.0
        ts_all.append(start + np.arange(n + 1) * step_seconds)
        px_all.append(path)
        vol_all.append(vol * weights / weights.sum())
    if not ts_all:
        return pd.DataFrame(columns=["ts", "price", "volume"])
    return pd.DataFrame({"ts": np.concatenate(ts_all).astype(np.int64), "price": np.concatenate(px_all),
                         "volume": np.concatenate(vol_all)})
