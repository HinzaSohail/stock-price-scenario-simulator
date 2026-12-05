"""Diagnostic: shows which PSX/Yahoo sources work on YOUR machine and what they return.
Usage: python check_live.py MEBL"""
import sys

from services import data_loader, live_quote as lq, psx_http

sym = (sys.argv[1] if len(sys.argv) > 1 else "MEBL").upper()
print("--- PSX portal nodes (dps.psx.com.pk is served by several nodes; some return 404 for data routes)")
for ip in psx_http.candidates():
    try:
        r = psx_http._send("GET", ip, f"/timeseries/eod/{sym}")
        print(f"  {ip:16} /timeseries/eod/{sym} -> HTTP {r.status_code}")
    except Exception as e:
        print(f"  {ip:16} FAIL {type(e).__name__}: {str(e)[:90]}")
print(f"--- live price sources for {sym}")
for name, fn, arg in (("PSX company page", lq._fetch_company_page, sym), ("PSX market watch", lq._fetch_market_watch, sym),
                      ("PSX intraday feed", lq._fetch_portal, sym), ("Yahoo Finance", lq._fetch_yahoo, sym + ".KA")):
    try:
        q = fn(arg)
        print(f"[OK]   {name}: price={q['price']} as_of={lq._to_pkt(q['as_of_epoch']):%Y-%m-%d %H:%M} PKT ldcp={q.get('ldcp')}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:160]}")
print("--- raw shape of PSX feeds (send me this if charts look wrong)")
for kind in ("eod", "int"):
    try:
        rows = psx_http.get(f"/timeseries/{kind}/{sym}").json().get("data") or []
        print(f"[{kind}] {len(rows)} rows; first 2: {rows[:2]}; last 2: {rows[-2:]}")
    except Exception as e:
        print(f"[{kind}] FAIL {type(e).__name__}: {str(e)[:140]}")
print("--- daily history sources")
for name, fn, arg in (("Yahoo", data_loader._fetch_yahoo, sym + ".KA"), ("PSX end-of-day feed", data_loader._fetch_psx_portal, sym)):
    try:
        df, src = fn(arg)
        print(f"[OK]   {name}: {len(df)} rows, {df['Date'].iloc[0]} -> {df['Date'].iloc[-1]} | {src}")
    except Exception as e:
        print(f"[FAIL] {name}: {str(e)[:160]}")
try:
    df, src = data_loader._fetch_psx_historical(sym, months=2)
    print(f"[OK]   PSX historical tables (2 months): {len(df)} rows, columns {list(df.columns)}")
except Exception as e:
    print(f"[FAIL] PSX historical tables: {str(e)[:160]}")
