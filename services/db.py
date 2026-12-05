"""SQLite storage (free, local): daily bars, intraday ticks and sync metadata."""
import os
import sqlite3
import threading
import time
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.environ.get("SPSS_DB") or Path(__file__).resolve().parent.parent / "data" / "market.db")
_lock = threading.Lock()
_ready = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_bars(symbol TEXT NOT NULL, date TEXT NOT NULL, open REAL, high REAL, low REAL,
  close REAL NOT NULL, volume REAL, PRIMARY KEY(symbol, date));
CREATE TABLE IF NOT EXISTS ticks(symbol TEXT NOT NULL, ts INTEGER NOT NULL, price REAL NOT NULL, volume REAL,
  PRIMARY KEY(symbol, ts));
CREATE TABLE IF NOT EXISTS meta(symbol TEXT NOT NULL, key TEXT NOT NULL, value TEXT, PRIMARY KEY(symbol, key));
"""


def connect():
    path = str(DB_PATH)
    with _lock:
        if path not in _ready:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            c = sqlite3.connect(path, timeout=30)
            c.executescript(SCHEMA)
            c.commit(); c.close()
            _ready.add(path)
    c = sqlite3.connect(path, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _clean(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def upsert_daily(symbol, df):
    rows = [(symbol, d.strftime("%Y-%m-%d"), _clean(o), _clean(h), _clean(l), float(c), _clean(v))
            for d, o, h, l, c, v in zip(df["Date"], df["Open"], df["High"], df["Low"], df["Close"], df["Volume"])]
    with connect() as c:
        c.executemany("INSERT OR REPLACE INTO daily_bars VALUES (?,?,?,?,?,?,?)", rows)
    return len(rows)


def backup(keep=5, min_hours=12):
    """Copy the whole database to data/backups/ before any history update (at most one backup per `min_hours`)."""
    import shutil
    d = DB_PATH.parent / "backups"
    d.mkdir(exist_ok=True)
    old = sorted(d.glob("market_*.db"))
    if old and time.time() - old[-1].stat().st_mtime < min_hours * 3600:
        return None
    if not DB_PATH.exists():
        return None
    src = sqlite3.connect(str(DB_PATH)); dst = sqlite3.connect(str(d / time.strftime("market_%Y%m%d_%H%M%S.db")))
    with dst:
        src.backup(dst)                                   # consistent copy even while the app is running
    src.close(); dst.close()
    for f in sorted(d.glob("market_*.db"))[:-keep]:
        f.unlink()
    return str(sorted(d.glob("market_*.db"))[-1].name)


def merge_daily(symbol, df, max_median_diff=0.01):
    """INCREMENTAL update of the master history. Nothing is ever deleted:
    stored rows stay; a new row with the same date fills/updates the stored values (a missing new value never erases a stored one).
    Safety check: if the new data disagree with the stored closes on the overlapping dates the update is refused."""
    old = get_daily(symbol)
    rep = {"symbol": symbol, "rows_before": int(len(old)), "first_before": None if old.empty else str(old["Date"].iloc[0].date()),
           "last_before": None if old.empty else str(old["Date"].iloc[-1].date()), "applied": True, "reason": None}
    new = df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    if len(old):
        m = old.merge(new[["Date", "Close"]], on="Date", suffixes=("_old", "_new"))
        if len(m) >= 20:
            rel = (m["Close_new"] / m["Close_old"] - 1).abs()
            if rel.median() > max_median_diff or (rel > 0.02).mean() > 0.3:
                rep.update(applied=False, reason=f"new data disagree with stored closes on {len(m)} overlapping days "
                           f"(median difference {rel.median() * 100:.2f}%); stored history was left untouched")
                return {**rep, "rows_after": rep["rows_before"], "first_after": rep["first_before"], "last_after": rep["last_before"], "added": 0}
        merged = new.set_index("Date").combine_first(old.set_index("Date")).reset_index().sort_values("Date")
    else:
        merged = new.sort_values("Date")
    upsert_daily(symbol, merged.drop_duplicates("Date", keep="last"))
    after = get_daily(symbol)
    rep.update(rows_after=int(len(after)), first_after=str(after["Date"].iloc[0].date()), last_after=str(after["Date"].iloc[-1].date()),
               added=int(len(after) - len(old)))
    assert len(after) >= len(old) and (old.empty or after["Date"].iloc[0] <= old["Date"].iloc[0]), "history coverage must never shrink"
    return rep


def replace_daily(symbol, df):
    """Replace a symbol's whole daily history (a full re-download supersedes older rows, e.g. wrongly dated ones)."""
    with connect() as c:
        c.execute("DELETE FROM daily_bars WHERE symbol=?", (symbol,))
    return upsert_daily(symbol, df)


def get_daily(symbol):
    with connect() as c:
        df = pd.read_sql_query("SELECT date AS Date, open AS Open, high AS High, low AS Low, close AS Close, "
                               "volume AS Volume FROM daily_bars WHERE symbol=? ORDER BY date", c, params=(symbol,))
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def recent_closes(symbol, n=40):
    with connect() as c:
        rows = c.execute("SELECT close FROM daily_bars WHERE symbol=? ORDER BY date DESC LIMIT ?", (symbol, n)).fetchall()
    return [r[0] for r in rows][::-1]


def insert_ticks(symbol, rows):
    """rows: iterable of (epoch_seconds, price, volume_or_None). Duplicate timestamps are ignored."""
    rows = [(symbol, int(t), float(p), _clean(v)) for t, p, v in rows]
    if not rows:
        return 0
    with connect() as c:
        before = c.total_changes
        c.executemany("INSERT OR IGNORE INTO ticks VALUES (?,?,?,?)", rows)
        return c.total_changes - before


def get_ticks(symbol, since=None):
    with connect() as c:
        df = pd.read_sql_query("SELECT ts, price, volume FROM ticks WHERE symbol=? AND ts>=? ORDER BY ts", c,
                               params=(symbol, int(since or 0)))
    return df


def set_meta(symbol, key, value):
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO meta VALUES (?,?,?)", (symbol, key, str(value)))


def get_meta(symbol, key, default=None):
    with connect() as c:
        r = c.execute("SELECT value FROM meta WHERE symbol=? AND key=?", (symbol, key)).fetchone()
    return r[0] if r else default


def status(symbols):
    out = []
    with connect() as c:
        for s in symbols:
            n, first, last = c.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM daily_bars WHERE symbol=?", (s,)).fetchone()
            tn, tlast = c.execute("SELECT COUNT(*), MAX(ts) FROM ticks WHERE symbol=?", (s,)).fetchone()
            years = round((pd.Timestamp(last) - pd.Timestamp(first)).days / 365.25, 2) if n else 0
            out.append({"symbol": s, "daily_rows": n, "first": first, "last": last, "years": years,
                        "ticks": tn, "last_tick": tlast, "source": get_meta(s, "daily_source"),
                        "synced": get_meta(s, "daily_sync")})
    return out


def now():
    return time.time()
