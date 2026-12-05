"""Walk-forward check of the forecast ranges: how often did the realised price land inside the predicted band?

At each origin t we calibrate GBM on the previous `window` days only (no look-ahead), build the model's quantiles
for the price `horizon` days later (closed form of the same GBM that the Monte Carlo samples), and record whether the
realised price fell below each quantile. A well-calibrated model gives ~5% below the 5th percentile, ~95% below the 95th.
"""
import numpy as np
from scipy.stats import norm

from models.gbm import TRADING_DAYS

LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)


def coverage_backtest(close, dates, horizon=21, window=756, step=5, max_points=150):
    close = np.asarray(close, dtype=float)
    n = len(close)
    if horizon < 1 or window < 30 or step < 1:
        raise ValueError("Invalid backtest settings.")
    if n < window + horizon + 20:
        raise ValueError(f"Not enough history: need at least {window + horizon + 20} daily observations, have {n}.")
    logr = np.diff(np.log(close))
    T = horizon / TRADING_DAYS
    z = norm.ppf(LEVELS)
    below = {l: 0 for l in LEVELS}
    widths, series, tests = [], [], 0
    origins = range(window, n - horizon, step)
    for t in origins:
        r = logr[t - window:t]                       # returns known at time t (index t-1 is the last one)
        sigma = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        mu_log = r.mean() * TRADING_DAYS
        center = np.log(close[t]) + mu_log * T       # mean of log growth over the horizon (= (mu - sigma^2/2) T)
        q = np.exp(center + sigma * np.sqrt(T) * z)
        real = close[t + horizon]
        for l, qv in zip(LEVELS, q):
            below[l] += real <= qv
        widths.append((q[4] - q[0]) / close[t])
        series.append((str(dates[t + horizon])[:10], float(real), float(q[0]), float(q[2]), float(q[4])))
        tests += 1
    emp = {l: below[l] / tests for l in LEVELS}
    cov90 = emp[0.95] - emp[0.05]
    cov50 = emp[0.75] - emp[0.25]
    keep = np.linspace(0, len(series) - 1, min(max_points, len(series))).astype(int)
    return {"n_tests": tests, "horizon": horizon, "window": window,
            "coverage_90": cov90, "coverage_50": cov50, "avg_width_pct": float(np.mean(widths) * 100),
            "calibration": [{"nominal": l, "empirical": emp[l]} for l in LEVELS],
            "series": [{"date": series[i][0], "real": series[i][1], "p5": series[i][2], "p50": series[i][3],
                        "p95": series[i][4]} for i in keep]}
