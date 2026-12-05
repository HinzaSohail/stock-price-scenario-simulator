"""Historical statistics and GBM parameter estimation."""
import numpy as np
import pandas as pd
from models.gbm import TRADING_DAYS


def analyze(df, years=None):
    """Statistics over the whole history, or only the last `years` years (the estimation window)."""
    windowed = None
    if years:
        cut = df["Date"].iloc[-1] - pd.Timedelta(days=int(float(years) * 365.25))
        w = df[df["Date"] >= cut]
        if len(w) >= 30 and len(w) < len(df):
            df, windowed = w, float(years)
    close = df["Close"]
    simple = close.pct_change().dropna()
    log_r = np.log(close / close.shift(1)).dropna()
    sigma_d = float(log_r.std(ddof=1))
    sigma_a = sigma_d * np.sqrt(TRADING_DAYS)
    mu_log_a = float(log_r.mean()) * TRADING_DAYS
    return {
        "n_returns": int(len(simple)),
        "avg_daily_return": float(simple.mean()),
        "annualized_return": float(simple.mean() * TRADING_DAYS),
        "daily_volatility": float(simple.std(ddof=1)),
        "annualized_volatility": float(sigma_a),
        "min_close": float(close.min()), "max_close": float(close.max()),
        "mean_close": float(close.mean()), "last_close": float(close.iloc[-1]),
        # GBM calibration: mu = mean(log return)*252 + sigma^2/2  (so E[S_T] = S0*exp(mu*T))
        "gbm_mu": float(mu_log_a + 0.5 * sigma_a ** 2),
        "gbm_sigma": float(sigma_a),
        "trading_days_per_year": TRADING_DAYS,
        "window_years": windowed, "window_rows": int(len(df)),
    }


def daily_returns_series(df):
    r = df["Close"].pct_change()
    return pd.DataFrame({"Date": df["Date"], "Return": r}).dropna()


def estimate_params(stats, tf, ticks=None):
    """(mu, sigma, note) for a time frame. mu always comes from daily history. For intraday frames sigma is taken
    from intraday bars (within-session returns only) when there are enough of them, else from daily history."""
    from . import bars as B
    mu, sigma, note = stats["gbm_mu"], stats["gbm_sigma"], "volatility from daily history"
    if tf in B.INTRADAY and ticks is not None and len(ticks):
        bars = B.ticks_to_bars(ticks, tf)
        r = np.log(bars["Close"] / bars["Close"].shift(1))
        same_day = pd.Series(bars.index.date, index=bars.index) == pd.Series(bars.index.date, index=bars.index).shift(1)
        r = r[same_day].dropna()
        if len(r) >= 200 and r.std(ddof=1) > 0:
            per_year = 252 * B.SESSION_MINUTES / B.INTRADAY[tf]
            sigma, note = float(r.std(ddof=1) * np.sqrt(per_year)), f"volatility from {len(r)} intraday {tf} returns"
    return mu, sigma, note
