"""Near-live PSX quotes from the free public PSX data portal (unofficial, may be delayed).

Sources, tried in order:
  1. Company page  https://dps.psx.com.pk/company/<SYMBOL>   (price, "As of" time, open/high/low, volume, LDCP)
  2. Market watch  https://dps.psx.com.pk/market-watch       (LDCP, open, high, low, current, volume; time = fetch time)
  3. Intraday feed https://dps.psx.com.pk/timeseries/int/<SYMBOL>
  4. Yahoo Finance (delayed / last available price)
Responses are cached for 30 s so the portal is not hammered.
"""
import html as _html
import re
import time
from datetime import datetime, timedelta, timezone

from .data_cleaning import DataError

PKT = timezone(timedelta(hours=5))               # Pakistan Standard Time, no DST
TTL_SECONDS = 30
_cache = {}


def market_status(now=None):
    """PSX regular session: Monday-Friday, about 09:30-15:30 PKT (public holidays not modelled)."""
    now = now or datetime.now(PKT)
    if now.weekday() >= 5:
        return "closed"
    return "open" if (9, 30) <= (now.hour, now.minute) < (15, 30) else "closed"


def next_open(now=None):
    """Next regular-session open (09:30 PKT on a weekday), as text. Public holidays are not modelled."""
    now = now or datetime.now(PKT)
    d = now.replace(hour=9, minute=30, second=0, microsecond=0)
    if now >= d or now.weekday() >= 5:
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%a %Y-%m-%d %H:%M") + " PKT"


def _to_pkt(epoch):
    dt = datetime.fromtimestamp(epoch, tz=PKT)
    if epoch > time.time() + 600:                # timestamp is "local time stored as UTC": show as-is
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc).replace(tzinfo=PKT)
    return dt


def parse_intraday(payload):
    """Latest tick price and the high/low of that tick's trading day. Rows: [timestamp, price, ...]."""
    rows = payload.get("data") if isinstance(payload, dict) else payload
    ticks = []
    for r in rows or []:
        try:
            ts, price = float(r[0]), float(r[1])
        except (TypeError, ValueError, IndexError):
            continue
        if price > 0 and ts > 0:
            ticks.append((ts / 1000.0 if ts > 1e11 else ts, price))
    if not ticks:
        raise DataError("No intraday ticks were returned (the market may be closed or the symbol inactive).")
    last_ts, last_price = max(ticks)
    day = _to_pkt(last_ts).date()
    today = [p for t, p in ticks if _to_pkt(t).date() == day]
    return {"price": last_price, "as_of_epoch": last_ts, "day_high": max(today), "day_low": min(today)}


_NUM = r"([\d,]+(?:\.\d+)?)"


def _num(x):
    return float(x.replace(",", ""))


def parse_company_page(html_text):
    """Extract the quote from the text of a PSX company page.
    Looks for:  Rs.551.39  6.26  (1.15%)  As of Tue, Nov 24, 2026 3:48 PM  Open  High  Low  Volume ... LDCP
    """
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html_text)
    text = _html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"Rs\.?\s*" + _NUM + r"\s+(-?[\d,]*\.?\d+)\s*\(\s*(-?[\d.]+)\s*%\s*\)", text)
    if not m:
        raise DataError("Could not find the price on the PSX company page (layout may have changed).")
    price, change = _num(m.group(1)), float(m.group(2).replace(",", ""))
    tail = text[m.end():]
    t = re.search(r"As of\s+(?:[A-Za-z]{3},\s+)?([A-Za-z]{3}\s+\d{1,2},\s+\d{4}\s+\d{1,2}:\d{2}\s*[AP]M)", tail)
    if not t:
        raise DataError("Price found but its timestamp was missing on the PSX company page.")
    dt = datetime.strptime(re.sub(r"\s+", " ", t.group(1)).replace(" AM", "AM").replace(" PM", "PM"),
                           "%b %d, %Y %I:%M%p").replace(tzinfo=PKT)
    after = tail[t.end():]

    def first(label):
        g = re.search(label + r"\s+" + _NUM, after)
        return _num(g.group(1)) if g else None
    hi, lo, ldcp = first("High"), first("Low"), first("LDCP")
    if price <= 0:
        raise DataError("Invalid price on the PSX company page.")
    return {"price": price, "as_of_epoch": dt.timestamp(), "open": first("Open"), "day_high": hi, "day_low": lo,
            "volume": first("Volume"), "ldcp": ldcp,
            "change": change if ldcp is None else price - ldcp}


def _fetch_company_page(symbol):
    from . import psx_http
    q = parse_company_page(psx_http.get(f"/company/{symbol}").text)
    q["source"] = "PSX data portal company page (dps.psx.com.pk), unofficial, may be delayed"
    return q


def parse_market_watch(html_text, symbol):
    """Row format: SYMBOL SECTOR LISTED-IN LDCP OPEN HIGH LOW CURRENT CHANGE CHANGE(%) VOLUME."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html_text)
    text = re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", text)))
    n = _NUM
    m = re.search(rf"\b{re.escape(symbol)}\b \d{{4}} \S+ {n} {n} {n} {n} {n} (-?[\d,]*\.?\d+) (-?[\d.]+) ?% {n}", text)
    if not m:
        raise DataError(f"{symbol} was not found in the PSX market-watch table.")
    ldcp, op, hi, lo, cur = (_num(m.group(i)) for i in range(1, 6))
    if cur <= 0:
        raise DataError("Invalid price in the PSX market-watch table.")
    return {"price": cur, "ldcp": ldcp, "open": op, "day_high": hi, "day_low": lo, "volume": _num(m.group(8)),
            "change": cur - ldcp, "as_of_epoch": time.time()}


def _fetch_market_watch(symbol):
    from . import psx_http
    q = parse_market_watch(psx_http.get("/market-watch").text, symbol)
    q["source"] = "PSX market watch (dps.psx.com.pk), unofficial; time shown is when it was fetched"
    return q


def parse_ticks(payload):
    """All intraday ticks as (epoch_seconds, price, volume_or_None). Rows look like [timestamp, price, volume]."""
    rows = payload.get("data") if isinstance(payload, dict) else payload
    out = []
    for r in rows or []:
        try:
            ts, price = float(r[0]), float(r[1])
            vol = float(r[2]) if len(r) > 2 and r[2] is not None else None
        except (TypeError, ValueError, IndexError):
            continue
        if price <= 0 or ts <= 0:
            continue
        ts = ts / 1000.0 if ts > 1e11 else ts
        if ts > time.time() + 600:                    # "local time stored as UTC" -> real UTC
            ts -= 5 * 3600
        out.append((int(ts), price, vol))
    return out


def fetch_ticks(symbol):
    from . import psx_http
    ticks = parse_ticks(psx_http.get(f"/timeseries/int/{symbol}").json())
    if not ticks:
        raise DataError("The PSX intraday feed returned no ticks (market closed or symbol inactive).")
    return ticks


def _fetch_portal(symbol):
    from . import psx_http
    q = parse_intraday(psx_http.get(f"/timeseries/int/{symbol}").json())
    q["source"] = "PSX data portal (dps.psx.com.pk), unofficial, may be delayed"
    return q


def _fetch_yahoo(symbol):
    try:
        import yfinance as yf
    except ImportError:
        raise DataError("yfinance is not installed.")
    h = yf.Ticker(symbol).history(period="5d", interval="1d")
    if h is None or h.empty:
        raise DataError("Yahoo Finance returned no recent price.")
    return {"price": float(h["Close"].iloc[-1]), "as_of_epoch": h.index[-1].timestamp(),
            "day_high": float(h["High"].iloc[-1]), "day_low": float(h["Low"].iloc[-1]),
            "source": "Yahoo Finance, delayed / last available price"}


def get_live_quote(ticker, stock):
    hit = _cache.get(ticker)
    if hit and time.time() - hit[0] < TTL_SECONDS:
        return hit[1]
    errors = []
    for fetch, sym in ((_fetch_company_page, stock.get("psx")), (_fetch_market_watch, stock.get("psx")),
                       (_fetch_portal, stock.get("psx")),
                       (_fetch_yahoo, stock.get("yahoo"))):
        if not sym:
            continue
        try:
            q = fetch(sym)
            dt = _to_pkt(q["as_of_epoch"])
            q.setdefault("day_high", None); q.setdefault("day_low", None)
            q.update({"ticker": ticker, "as_of": dt.strftime("%Y-%m-%d %H:%M") + " PKT",
                      "as_of_date": dt.strftime("%Y-%m-%d"), "market": market_status(),
                      "fetched_epoch": time.time()})
            _cache[ticker] = (time.time(), q)
            return q
        except Exception as e:
            errors.append(str(e)[:100])
    raise DataError(f"Live price unavailable for {ticker} ({'; '.join(errors)}). Showing historical data only.")
