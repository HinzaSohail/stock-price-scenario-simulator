"""Fills and refreshes the local database from free online sources."""
import time

from . import data_loader, db, live_quote
from .data_cleaning import DataError, clean_dataframe

MIN_YEARS = 5.0


def _years(df):
    return (df["Date"].iloc[-1] - df["Date"].iloc[0]).days / 365.25 if len(df) > 1 else 0.0


def needs_sync(symbol):
    now = time.time()
    attempt = float(db.get_meta(symbol, "daily_attempt", 0))
    df = db.get_daily(symbol)
    if df.empty:
        return now - attempt > 300                      # retry an empty database every 5 minutes at most
    if now - float(db.get_meta(symbol, "daily_sync", 0)) > 12 * 3600 and now - attempt > 3600:
        return True
    return _years(df) < MIN_YEARS and now - attempt > 6 * 3600


def _has_ohlc(df):
    return bool(((df["High"] - df["Low"]).abs() > 0).mean() > 0.5) if df["High"].notna().any() else False


def _enrich_ohlc(df, psx_symbol, months=18):
    """Fill real Open/High/Low for the last `months` months from the official PSX historical tables."""
    try:
        h, _ = data_loader._fetch_psx_historical(psx_symbol, months)
    except DataError:
        return df, False
    h, _ = clean_dataframe(h, require_all_columns=False) if len(h) >= 30 else (h.dropna(subset=["Close"]), None)
    d = df.set_index("Date")
    d.update(h.set_index("Date")[["Open", "High", "Low"]])
    return d.reset_index(), True


def sync_daily(symbol, force=False):
    """Download daily history, keep the longest, and store it (replacing the symbol's old rows).
    Order: Yahoo (full OHLC, many years) -> PSX end-of-day feed (about 5 years, close/volume/open only);
    if High/Low are missing the recent months are filled from the official PSX historical tables."""
    stock = data_loader._find_stock(symbol)
    db.set_meta(symbol, "daily_attempt", time.time())
    best, errors = None, []
    for fetch, sym in ((data_loader._fetch_yahoo, stock.get("yahoo")), (data_loader._fetch_psx_portal, stock.get("psx"))):
        if not sym:
            continue
        try:
            raw, source = fetch(sym)
            df, _ = clean_dataframe(raw, require_all_columns=False)
            if best is None or _years(df) > _years(best[0]) + 0.1:
                best = (df, source)
            if _years(best[0]) >= MIN_YEARS and _has_ohlc(best[0]):
                break
        except Exception as e:
            errors.append(f"{type(e).__name__}: {str(e)[:100]}")
    if best is None:                                      # last resort: the official monthly tables (slow, ~1 request/month)
        try:
            raw, source = data_loader._fetch_psx_historical(stock.get("psx") or symbol, months=72)
            df, _ = clean_dataframe(raw, require_all_columns=False)
            best = (df, source)
        except Exception as e:
            errors.append(f"{type(e).__name__}: {str(e)[:100]}")
    if best is None:
        raise DataError(f"Could not download history for {symbol} ({'; '.join(errors)}).")
    df, source = best
    if not _has_ohlc(df) and stock.get("psx") and "historical tables" not in source:
        df, ok = _enrich_ohlc(df, stock["psx"])
        if ok:
            source += " + recent OHLC from PSX historical tables"
    db.backup()                                           # safety copy of the whole database (once per 12 hours)
    rep = db.merge_daily(symbol, df)                      # incremental merge: the existing master history is never replaced
    if not rep["applied"]:
        raise DataError(f"{symbol}: {rep['reason']}.")
    db.set_meta(symbol, "daily_sync", time.time())
    db.set_meta(symbol, "daily_source", source)
    full = db.get_daily(symbol)
    return {"symbol": symbol, "rows": rep["rows_after"], "years": round(_years(full), 2), "source": source, "added": rep["added"],
            "first": rep["first_after"], "last": rep["last_after"], "rows_before": rep["rows_before"]}


def backfill_ticks(symbol):
    """Store today's intraday ticks from the PSX intraday feed (if it answers)."""
    stock = data_loader._find_stock(symbol)
    ticks = live_quote.fetch_ticks(stock.get("psx") or symbol)
    return db.insert_ticks(symbol, ticks)


def collect_once(stocks=None):
    """Poll the live quote of every stock and store it as a tick (volume = increase since the previous poll)."""
    n = 0
    for st in stocks or data_loader.list_stocks():
        sym = st["ticker"]
        try:
            q = live_quote.get_live_quote(sym, st)
        except DataError:
            continue
        day, cum = q.get("as_of_date"), q.get("volume")
        prev = db.get_meta(sym, "cumvol")
        vol = None
        if cum is not None and prev:
            pday, pcum = prev.split("|")
            if pday == day and cum >= float(pcum):
                vol = cum - float(pcum)
        if cum is not None:
            db.set_meta(sym, "cumvol", f"{day}|{cum}")
        n += db.insert_ticks(sym, [(int(q["as_of_epoch"]), q["price"], vol)])
    return n
