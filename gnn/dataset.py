"""Turns company histories into (days x companies x features) arrays for the GNN, and a leakage-safe Scaler."""
import numpy as np
import pandas as pd

HORIZON = 21                     # next month = 21 trading days
FEATURES = ["ret1", "ret5", "ret21", "vol21", "hl_pct", "co_pct", "sma20_ratio", "ema12_ratio", "mom10", "vol_ratio"]


def feature_frame(df):
    d = df.set_index("Date"); c = d["Close"]; lr = np.log(c / c.shift(1)); f = pd.DataFrame(index=d.index)
    f["ret1"], f["ret5"], f["ret21"] = lr, np.log(c / c.shift(5)), np.log(c / c.shift(21))
    f["vol21"] = lr.rolling(21).std()
    f["hl_pct"], f["co_pct"] = (d["High"] - d["Low"]) / c, (c - d["Open"]) / d["Open"]
    f["sma20_ratio"], f["ema12_ratio"] = c / c.rolling(20).mean() - 1, c / c.ewm(span=12, adjust=False).mean() - 1
    f["mom10"] = c / c.shift(10) - 1
    v = d["Volume"].where(d["Volume"] > 0)
    f["vol_ratio"] = np.log(v / v.rolling(20).mean())
    f["close"] = c
    return f


def build_dataset(dfs, horizon=HORIZON, max_missing=0.2):
    """dfs: {symbol: DataFrame}. Uses only dates on which ALL companies traded. A feature that is mostly missing for any
    company (for example High/Low when the source had none) is dropped for everybody and reported, never filled with fake values."""
    names = list(dfs)
    frames = {s: feature_frame(dfs[s]) for s in names}
    keep = [f for f in FEATURES if all(frames[s][f].isna().mean() <= max_missing for s in names)]
    dropped = [f for f in FEATURES if f not in keep]
    if "ret1" not in keep:
        raise ValueError("Return features are missing.")
    common, union = None, set()
    for s in names:
        idx = frames[s].index; union |= set(idx); common = idx if common is None else common.intersection(idx)
    dates = common.sort_values()
    X = np.stack([frames[s].loc[dates, keep].to_numpy(float) for s in names], axis=1)
    close = np.stack([frames[s].loc[dates, "close"].to_numpy(float) for s in names], axis=1)
    y = np.full((len(dates), len(names)), np.nan)
    if len(dates) > horizon:
        y[:-horizon] = np.log(close[horizon:] / close[:-horizon])          # log return over the next `horizon` days
    row_ok = np.isfinite(X).all(axis=(1, 2))
    return {"names": names, "dates": dates, "X": X, "y": y, "close": close, "features": keep, "dropped_features": dropped,
            "row_ok": row_ok, "horizon": horizon, "dates_dropped": int(len(union) - len(dates))}


def labelled_rows(ds):
    """Row indices that have complete features AND a known target (the last `horizon` rows have no target yet)."""
    return np.where(ds["row_ok"] & np.isfinite(ds["y"]).all(axis=1))[0]


class Scaler:
    """Standardises features and target with statistics of the TRAINING rows only (no look-ahead)."""
    def fit(self, X, y):
        self.mu, self.sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8
        self.ymu, self.ysd = float(y.mean()), float(y.std()) + 1e-8
        return self

    def x(self, X):
        return (X - self.mu) / self.sd

    def y(self, y):
        return (y - self.ymu) / self.ysd

    def inv_y(self, z):
        return z * self.ysd + self.ymu
