"""Audit of the stored master dataset (read-only) and import of another market.db. Nothing here deletes or shortens history."""
import sqlite3

import numpy as np
import pandas as pd

from . import data_loader, db


def audit(symbols=None):
    symbols = symbols or [s["ticker"] for s in data_loader.list_stocks()]
    rows, names = [], {s["ticker"]: s["name"] for s in data_loader.list_stocks()}
    for sym in symbols:
        d = db.get_daily(sym)
        if d.empty:
            rows.append({"symbol": sym, "name": names.get(sym, sym), "rows": 0, "status": "no data"})
            continue
        gaps = d["Date"].diff().dt.days.dropna()
        wk = pd.bdate_range(d["Date"].iloc[0], d["Date"].iloc[-1])
        rows.append({"symbol": sym, "name": names.get(sym, sym), "rows": int(len(d)), "first": str(d["Date"].iloc[0].date()), "last": str(d["Date"].iloc[-1].date()),
                     "years": round((d["Date"].iloc[-1] - d["Date"].iloc[0]).days / 365.25, 2), "duplicate_dates": int(d["Date"].duplicated().sum()),
                     "missing_weekdays": int(len(wk) - len(d)), "gaps_over_10_days": int((gaps > 10).sum()), "longest_gap_days": int(gaps.max()) if len(gaps) else 0,
                     "invalid_rows": int(((d["Close"] <= 0) | (d["High"] < d["Low"])).sum()),
                     "share_with_ohlc": round(float(((d["High"] - d["Low"]).abs() > 0).mean()), 3), "share_with_volume": round(float(d["Volume"].notna().mean()), 3),
                     "source": db.get_meta(sym, "daily_source"), "status": "ok"})
    ok = [r for r in rows if r["rows"]]
    return {"companies": rows, "columns": ["Date", "Open", "High", "Low", "Close", "Volume"], "companies_with_data": len(ok), "companies_total": len(rows),
            "total_rows": int(sum(r["rows"] for r in ok)), "earliest": min((r["first"] for r in ok), default=None), "latest": max((r["last"] for r in ok), default=None),
            "note": "Missing weekdays include public holidays, so a few hundred over many years is normal."}


def audit_text(a):
    out = [f"Master dataset: {a['companies_with_data']} of {a['companies_total']} companies have data, {a['total_rows']:,} daily rows, "
           f"{a['earliest']} -> {a['latest']}", f"Columns: {', '.join(a['columns'])}", "-" * 118,
           f"{'symbol':7}{'rows':>7}{'first':>12}{'last':>12}{'years':>7}{'dups':>6}{'missing wd':>11}{'gaps>10d':>9}{'invalid':>8}{'OHLC%':>7}{'vol%':>6}  source"]
    for r in a["companies"]:
        if not r["rows"]:
            out.append(f"{r['symbol']:7}{'-':>7}  no stored data (run: python manage.py sync {r['symbol']})"); continue
        out.append(f"{r['symbol']:7}{r['rows']:>7}{r['first']:>12}{r['last']:>12}{r['years']:>7}{r['duplicate_dates']:>6}{r['missing_weekdays']:>11}{r['gaps_over_10_days']:>9}"
                   f"{r['invalid_rows']:>8}{r['share_with_ohlc'] * 100:>7.0f}{r['share_with_volume'] * 100:>6.0f}  {(r['source'] or '')[:40]}")
    out.append(a["note"]); return "\n".join(out)


def import_db(path):
    """Merge daily bars, ticks and metadata of ANOTHER market.db (for example from an older project folder) into the current one."""
    src = sqlite3.connect(str(path)); report = []
    syms = [r[0] for r in src.execute("SELECT DISTINCT symbol FROM daily_bars")]
    db.backup(min_hours=0)
    for sym in syms:
        d = pd.read_sql_query("SELECT date AS Date, open AS Open, high AS High, low AS Low, close AS Close, volume AS Volume FROM daily_bars WHERE symbol=? ORDER BY date", src, params=(sym,))
        d["Date"] = pd.to_datetime(d["Date"]); report.append(db.merge_daily(sym, d))
    ticks = 0
    for sym, ts, price, vol in src.execute("SELECT symbol, ts, price, volume FROM ticks"):
        ticks += db.insert_ticks(sym, [(ts, price, vol)])
    for sym, k, v in src.execute("SELECT symbol, key, value FROM meta"):
        if db.get_meta(sym, k) is None:
            db.set_meta(sym, k, v)
    src.close(); return {"companies": report, "ticks_added": ticks}
