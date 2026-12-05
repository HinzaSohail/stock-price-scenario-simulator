"""Timeframes: intraday bars (1m..4h) built from ticks, daily/weekly/monthly bars from daily history,
plus helpers for the future time axis of a forecast. All times are naive Pakistan time (UTC+5)."""
from datetime import timedelta

import numpy as np
import pandas as pd

INTRADAY = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
DAILY = ("1D", "1W", "1M")
ALL_TFS = list(INTRADAY) + list(DAILY)
SESSION_OPEN_MIN, SESSION_CLOSE_MIN = 9 * 60 + 30, 15 * 60 + 30      # PSX regular session 09:30-15:30
SESSION_MINUTES = SESSION_CLOSE_MIN - SESSION_OPEN_MIN               # 360
MAX_STEPS = {"1m": 1000, "5m": 1000, "15m": 1000, "30m": 1000, "1h": 1000, "4h": 1000, "1D": 1260, "1W": 260, "1M": 60}
DEFAULT_STEPS = {"1m": 60, "5m": 48, "15m": 32, "30m": 26, "1h": 24, "4h": 12, "1D": 63, "1W": 26, "1M": 12}


def is_intraday(tf):
    return tf in INTRADAY


def dt_years(tf):
    """Length of one step in years (252 trading days, 360-minute sessions)."""
    if tf in INTRADAY:
        return INTRADAY[tf] / (252.0 * SESSION_MINUTES)
    return {"1D": 1, "1W": 5, "1M": 21}[tf] / 252.0


def ticks_to_bars(ticks, tf):
    """ticks: DataFrame[ts, price, volume] -> DataFrame indexed by PKT bar start with Open/High/Low/Close/Volume."""
    m = INTRADAY[tf]
    if ticks is None or len(ticks) == 0:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    t = pd.to_datetime(ticks["ts"], unit="s") + pd.Timedelta(hours=5)
    s = pd.DataFrame({"price": ticks["price"].values, "volume": ticks["volume"].values}, index=t)
    rule, off = f"{m}min", pd.Timedelta(minutes=SESSION_OPEN_MIN) % pd.Timedelta(minutes=m)
    ohlc = s["price"].resample(rule, offset=off).ohlc()
    vol = s["volume"].resample(rule, offset=off).sum(min_count=1)
    out = ohlc.join(vol.rename("volume")).dropna(subset=["close"])
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    return out


def daily_to_bars(df, tf):
    """df: DataFrame[Date, Open, High, Low, Close, Volume] -> same layout indexed by Date."""
    d = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
    if tf == "1D":
        return d
    rule = "W-FRI" if tf == "1W" else "ME"
    try:
        g = d.resample(rule)
    except ValueError:                                   # pandas < 2.2
        g = d.resample("M")
    out = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return out.dropna(subset=["Close"])


def _next_session_time(dt, minutes):
    dt = dt + timedelta(minutes=minutes)
    while True:
        if dt.weekday() >= 5:
            dt = (dt + timedelta(days=1)).replace(hour=9, minute=30, second=0, microsecond=0)
            continue
        t = dt.hour * 60 + dt.minute
        if t < SESSION_OPEN_MIN:
            dt = dt.replace(hour=9, minute=30, second=0, microsecond=0)
        elif t >= SESSION_CLOSE_MIN:
            dt = (dt + timedelta(days=1)).replace(hour=9, minute=30, second=0, microsecond=0)
            continue
        return dt


def future_times(last, tf, n):
    """Anchor (the last bar time) followed by n future step times that skip weekends and non-session hours."""
    last = pd.Timestamp(last).to_pydatetime()
    out = [last]
    for _ in range(n):
        if tf in INTRADAY:
            last = _next_session_time(last, INTRADAY[tf])
        elif tf == "1D":
            last = last + timedelta(days=1)
            while last.weekday() >= 5:
                last += timedelta(days=1)
        elif tf == "1W":
            last = last + timedelta(days=7)
        else:
            last = (pd.Timestamp(last) + pd.offsets.MonthEnd(1)).to_pydatetime()
        out.append(last)
    fmt = "%Y-%m-%d %H:%M:%S" if tf in INTRADAY else "%Y-%m-%d"
    return [t.strftime(fmt) for t in out]


def bars_payload(bars, tf, limit=0):
    if limit and len(bars) > limit:
        bars = bars.iloc[-limit:]
    fmt = "%Y-%m-%d %H:%M:%S" if tf in INTRADAY else "%Y-%m-%d"
    col = lambda c: [None if pd.isna(v) else round(float(v), 4) for v in bars[c]]
    return {"tf": tf, "times": [t.strftime(fmt) for t in bars.index], "open": col("Open"), "high": col("High"),
            "low": col("Low"), "close": col("Close"),
            "volume": [None if pd.isna(v) else float(v) for v in bars["Volume"]]}
