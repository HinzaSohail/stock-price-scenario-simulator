"""Background collector: keeps daily history fresh and records live ticks while the market is open."""
import threading
import time

from . import data_loader, ingest
from .data_cleaning import DataError
from .live_quote import market_status

_started = False


def _log(msg):
    print(f"[collector] {msg}", flush=True)


def _loop():
    first, last_daily = True, 0.0
    while True:
        try:
            stocks = data_loader.list_stocks()
            if first or time.time() - last_daily > 6 * 3600:
                for st in stocks:
                    if ingest.needs_sync(st["ticker"]):
                        try:
                            r = ingest.sync_daily(st["ticker"])
                            _log(f"{r['symbol']}: {r['rows']} daily rows, {r['years']} years ({r['source']})")
                        except DataError as e:
                            _log(f"{st['ticker']}: daily sync failed: {str(e)[:140]}")
                last_daily = time.time()
            if first:
                for st in stocks:
                    try:
                        _log(f"{st['ticker']}: {ingest.backfill_ticks(st['ticker'])} intraday ticks backfilled")
                    except Exception as e:
                        _log(f"tick backfill skipped ({str(e)[:90]}); intraday bars will be built from live quotes instead")
                        break
            if first or market_status() == "open":
                ingest.collect_once(stocks)
        except Exception as e:
            _log(f"error: {e}")
        first = False
        time.sleep(30)


def start():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_loop, name="collector", daemon=True).start()
