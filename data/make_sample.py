"""Generates data/sample_stock_data.csv: ARTIFICIAL demo prices (fixed seed). Not real market data."""
import numpy as np, pandas as pd
rng = np.random.default_rng(2024)
dates = pd.bdate_range("2021-01-04", periods=1400)   # about 5.4 years
close = 100 * np.exp(np.cumsum(0.0004 + 0.015 * rng.standard_normal(len(dates))))
open_ = np.concatenate([[100], close[:-1]]) * (1 + 0.002 * rng.standard_normal(len(dates)))
high = np.maximum(open_, close) * (1 + np.abs(0.004 * rng.standard_normal(len(dates))))
low = np.minimum(open_, close) * (1 - np.abs(0.004 * rng.standard_normal(len(dates))))
vol = rng.integers(200_000, 2_000_000, len(dates))
pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Open": open_.round(2), "High": high.round(2),
              "Low": low.round(2), "Close": close.round(2), "Volume": vol}).to_csv(
    "data/sample_stock_data.csv", index=False)
