"""Dataset access: sample CSV, user uploads, and free market-data sources (best effort)."""
import io
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .data_cleaning import DataError, clean_dataframe

BASE = Path(__file__).resolve().parent.parent
DATA_DIR, UPLOAD_DIR, CACHE_DIR = BASE / "data", BASE / "data" / "uploads", BASE / "data" / "cache"
SAMPLE_FILE = DATA_DIR / "sample_stock_data.csv"
UUID_RE = re.compile(r"^[0-9a-f]{32}$")
TICKER_RE = re.compile(r"^[A-Z0-9]{1,10}$")
CACHE_MAX_AGE = 12 * 3600          # history cache is refreshed automatically after 12 hours


def list_stocks():
    with open(DATA_DIR / "stocks.json", encoding="utf-8") as f:
        return json.load(f)


def _find_stock(ticker):
    for s in list_stocks():
        if s["ticker"] == ticker:
            return s
    raise DataError("Unknown ticker.")


# ---------- sources ----------
def load_sample():
    df, rep = clean_dataframe(pd.read_csv(SAMPLE_FILE))
    return df, {"id": "sample", "name": "SAMPLE DATA (synthetic demo - not real PSX prices)",
                "source": "Bundled demonstration CSV, artificially generated", "is_sample": True,
                "cleaning": rep}


def save_upload(file_bytes):
    """Validate an uploaded CSV, store the CLEANED copy under a random id."""
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception:
        raise DataError("Could not read the file as CSV. Please check the format.")
    df, rep = clean_dataframe(raw)
    uid = uuid.uuid4().hex
    df.to_csv(UPLOAD_DIR / f"{uid}.csv", index=False)
    return uid, df, rep


def load_upload(uid):
    if not UUID_RE.match(uid):
        raise DataError("Invalid dataset id.")
    path = UPLOAD_DIR / f"{uid}.csv"
    if not path.exists():
        raise DataError("Uploaded dataset not found (it may have been removed). Please upload again.")
    df, rep = clean_dataframe(pd.read_csv(path))
    return df, {"id": f"upload:{uid}", "name": "Uploaded CSV", "source": "User-uploaded CSV file",
                "is_sample": False, "cleaning": rep}


def _fetch_yahoo(symbol):
    """Daily history from Yahoo Finance. Tries the longest period first; some PSX symbols fail with period="max"
    but work with a shorter one."""
    try:
        import yfinance as yf
    except ImportError:
        raise DataError("yfinance is not installed.")
    errors = []
    for period in ("max", "20y", "15y", "10y", "7y", "5y", "3y", "1y"):
        try:
            raw = yf.Ticker(symbol).history(period=period, auto_adjust=False)
        except Exception as e:
            errors.append(f"{period}: {str(e)[:60]}")
            continue
        if raw is not None and not raw.empty:
            raw = raw.reset_index()
            if getattr(raw["Date"].dt, "tz", None) is not None:
                raw["Date"] = raw["Date"].dt.tz_localize(None)       # keep the local calendar day (no UTC shift)
            return raw[["Date", "Open", "High", "Low", "Close", "Volume"]], f"Yahoo Finance (yfinance, period {period})"
    raise DataError(f"Yahoo Finance returned no data for {symbol}.")


def _fetch_psx_portal(symbol):
    """Public PSX end-of-day endpoint (unofficial, format may change). Handles 3-, 4- and 6-column rows;
    High/Low are left empty when the portal does not provide them (never invented)."""
    from . import psx_http
    rows = psx_http.get(f"/timeseries/eod/{symbol}", timeout=25).json().get("data") or []
    if not rows:
        raise DataError(f"PSX portal returned no data for {symbol}.")
    df = pd.DataFrame(rows)
    n = df.shape[1]
    if n >= 6:
        df = df.iloc[:, :6]; df.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    elif n == 4:
        df.columns = ["Date", "Close", "Volume", "Open"]
    elif n == 3:
        df.columns = ["Date", "Close", "Volume"]; df["Open"] = float("nan")
    else:
        raise DataError("Unexpected PSX end-of-day format.")
    for c in ("High", "Low"):
        if c not in df.columns:
            df[c] = float("nan")
    ts = pd.to_numeric(df["Date"], errors="coerce")
    ts = ts / 1000.0 if ts.dropna().gt(1e11).any() else ts
    df["Date"] = pd.to_datetime(ts, unit="s", errors="coerce") + pd.Timedelta(hours=5)   # same calendar day either way
    return df, "PSX data portal (dps.psx.com.pk)"


def _fetch_psx_historical(symbol, months=18):
    """Official monthly historical tables (POST /historical): real Open/High/Low/Close/Volume, latest first."""
    import io
    from . import psx_http
    now, frames = datetime.now(timezone.utc) + pd.Timedelta(hours=5), []
    for k in range(months):
        y, m = now.year, now.month - k
        while m <= 0:
            m, y = m + 12, y - 1
        try:
            r = psx_http.post("/historical", {"symbol": symbol, "month": m, "year": y})
            t = pd.read_html(io.StringIO(r.text), thousands=",")[0]
        except DataError:
            raise
        except Exception:
            continue                                       # month without a table (e.g. before listing)
        t.columns = [str(c).strip().title() for c in t.columns]
        frames.append(t)
    if not frames:
        raise DataError(f"PSX historical tables returned nothing for {symbol}.")
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]], "PSX historical tables (dps.psx.com.pk)"


def load_market(ticker, refresh=False):
    """Daily history for a PSX ticker from the local SQLite database (synced from free online sources)."""
    from . import db, ingest
    if not TICKER_RE.match(ticker):
        raise DataError("Invalid ticker.")
    stock = _find_stock(ticker)
    err = None
    if refresh or ingest.needs_sync(ticker):
        try:
            ingest.sync_daily(ticker, force=refresh)
        except DataError as e:
            err = str(e)
    raw = db.get_daily(ticker)
    if len(raw) < 30:
        raise DataError(err or f"No stored history for {ticker} yet. Run: python manage.py sync {ticker}  "
                               "(or upload a CSV).")
    df, rep = clean_dataframe(raw, require_all_columns=False)
    src = db.get_meta(ticker, "daily_source") or "database"
    synced = db.get_meta(ticker, "daily_sync")
    when = datetime.fromtimestamp(float(synced), timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if synced else "unknown"
    return df, {"id": f"psx:{ticker}", "name": f"{stock['name']} ({ticker})",
                "source": f"Local database, history from {src}; last synced {when}; historical, not live",
                "is_sample": False, "cleaning": rep}


def load_dataset(dataset_id, refresh=False):
    if dataset_id == "sample":
        return load_sample()
    if dataset_id.startswith("upload:"):
        return load_upload(dataset_id.split(":", 1)[1])
    if dataset_id.startswith("psx:"):
        return load_market(dataset_id.split(":", 1)[1], refresh=refresh)
    raise DataError("Unknown dataset.")


# ---------- Yahoo intraday fallback (used only when the local tick database has too little data) ----------
YF_INTERVAL = {"1m": ("1m", "5d"), "5m": ("5m", "1mo"), "15m": ("15m", "1mo"), "30m": ("30m", "1mo"),
               "1h": ("60m", "3mo"), "4h": ("60m", "6mo")}
_yi_cache = {}


def fetch_yahoo_intraday(symbol, tf):
    import time as _t
    key = (symbol, tf)
    hit = _yi_cache.get(key)
    if hit and _t.time() - hit[0] < 60:
        return hit[1]
    try:
        import yfinance as yf
    except ImportError:
        raise DataError("yfinance is not installed.")
    iv, per = YF_INTERVAL[tf]
    h = yf.Ticker(symbol).history(period=per, interval=iv)
    if h is None or h.empty:
        raise DataError("Yahoo Finance has no intraday data for this symbol.")
    idx = h.index
    idx = (idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx) + pd.Timedelta(hours=5)
    out = h[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = idx
    if tf == "4h":
        out = out.resample("240min", offset=pd.Timedelta(minutes=90)).agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    _yi_cache[key] = (_t.time(), out)
    return out
