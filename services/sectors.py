"""Sector grouping of the company list (data/stocks.json). The GNN works on ONE sector at a time, at most 10 companies."""
from . import data_loader
from .data_cleaning import DataError

MAX_GNN_COMPANIES = 10


def sector_map():
    out = {}
    for s in data_loader.list_stocks():
        out.setdefault(s.get("sector") or "Other", []).append(s)
    return out


def members(sector, symbols=None):
    """Companies of a sector (optionally a chosen subset), limited to MAX_GNN_COMPANIES."""
    m = sector_map()
    if sector not in m:
        raise DataError(f"Unknown sector '{sector}'. Available: {', '.join(sorted(m))}.")
    stocks = m[sector]
    if symbols:
        wanted = [str(x).upper() for x in symbols]
        unknown = [w for w in wanted if w not in {s['ticker'] for s in stocks}]
        if unknown:
            raise DataError(f"Not in sector {sector}: {', '.join(unknown)}.")
        stocks = [s for s in stocks if s["ticker"] in wanted]
    if len(stocks) > MAX_GNN_COMPANIES:
        stocks = stocks[:MAX_GNN_COMPANIES]
    return stocks
