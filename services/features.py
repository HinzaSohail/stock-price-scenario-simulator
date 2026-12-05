"""Historical features of PSX stocks, read from the local database (no network).
Used by the sector dashboard, the correlation graph and the GNN. Missing data is REPORTED, never invented."""
import numpy as np
import pandas as pd

from . import data_loader, db
from .data_cleaning import DataError, clean_dataframe

MIN_ROWS = 120
DERIVED = ["DailyReturn", "LogReturn", "Volatility", "HLPct", "COPct", "SMA20", "EMA12", "Momentum10"]
PANEL_COLUMNS = ["Date", "Company", "Open", "High", "Low", "Close", "Volume"] + DERIVED


def add_features(df):
    """Derived columns: daily/log return, 20-day annualised volatility, High-Low %, Close-Open %, SMA 20, EMA 12, 10-day momentum."""
    d = df.copy(); c = d["Close"]
    d["DailyReturn"] = c.pct_change()
    d["LogReturn"] = np.log(c / c.shift(1))
    d["Volatility"] = d["LogReturn"].rolling(20).std() * np.sqrt(252)
    d["HLPct"] = (d["High"] - d["Low"]) / c * 100
    d["COPct"] = (c - d["Open"]) / d["Open"] * 100
    d["SMA20"] = c.rolling(20).mean()
    d["EMA12"] = c.ewm(span=12, adjust=False).mean()
    d["Momentum10"] = c / c.shift(10) - 1
    return d


def load_company(symbol, years=5):
    """(DataFrame with features, report) for one company; raises DataError with a clear message if unusable."""
    stock = data_loader._find_stock(symbol)
    raw = db.get_daily(symbol)
    if len(raw) < MIN_ROWS:
        raise DataError(f"{symbol}: only {len(raw)} stored daily rows (need {MIN_ROWS}). Run: python manage.py sync {symbol}")
    raw = raw[raw["Date"] >= raw["Date"].max() - pd.Timedelta(days=int(float(years) * 365.25))]
    missing = {c.lower(): int(raw[c].isna().sum()) for c in ("Open", "High", "Low", "Volume")}
    clean, rep = clean_dataframe(raw, require_all_columns=False)
    out = add_features(clean).reset_index(drop=True)
    report = {"symbol": symbol, "name": stock["name"], "status": "ok", "rows": int(len(out)),
              "first": out["Date"].iloc[0].strftime("%Y-%m-%d"), "last": out["Date"].iloc[-1].strftime("%Y-%m-%d"),
              "years": round((out["Date"].iloc[-1] - out["Date"].iloc[0]).days / 365.25, 2),
              "missing_values": missing, "rows_removed_by_cleaning": int(rep["rows_in"] - rep["rows_out"])}
    return out, report


def load_many(symbols, years=5):
    """({symbol: DataFrame}, [reports]); a company that cannot be loaded gets an error report and the others continue."""
    dfs, reports = {}, []
    for s in symbols:
        try:
            dfs[s], rep = load_company(s, years)
            reports.append(rep)
        except DataError as e:
            reports.append({"symbol": s, "name": next((x["name"] for x in data_loader.list_stocks() if x["ticker"] == s), s),
                            "status": "error", "message": str(e)})
    return dfs, reports


def build_panel(symbols, years=5):
    """Long table with the required columns (Date, Company, Open, High, Low, Close, Volume) plus derived features."""
    dfs, reports = load_many(symbols, years)
    if not dfs:
        return pd.DataFrame(columns=PANEL_COLUMNS), reports
    panel = pd.concat([d.assign(Company=s) for s, d in dfs.items()], ignore_index=True)
    return panel[PANEL_COLUMNS], reports
