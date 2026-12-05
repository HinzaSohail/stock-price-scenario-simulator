"""Validation and cleaning of historical price data."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
PRICE_COLS = ["Open", "High", "Low", "Close"]
MIN_ROWS = 30


class DataError(ValueError):
    """Raised with a user-friendly message when data cannot be used."""


def clean_dataframe(df, require_all_columns=True):
    """Return (clean_df, report). Raises DataError when the data is unusable."""
    if df is None or df.empty:
        raise DataError("The dataset is empty.")
    df = df.copy()
    df.columns = [str(c).strip().title() for c in df.columns]
    needed = REQUIRED_COLUMNS if require_all_columns else ["Date", "Close"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}. "
                        f"Expected: {', '.join(REQUIRED_COLUMNS)}.")
    for c in REQUIRED_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[REQUIRED_COLUMNS]
    report = {"rows_in": int(len(df)), "bad_dates": 0, "bad_prices": 0, "duplicates": 0,
              "missing_filled": 0, "negative_volume": 0, "inconsistent_high_low": 0}

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    report["bad_dates"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])

    for c in PRICE_COLS + ["Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    bad = df["Close"].isna() | ~np.isfinite(df["Close"]) | (df["Close"] <= 0)
    report["bad_prices"] = int(bad.sum())
    df = df[~bad]

    for c in ["Open", "High", "Low"]:               # non-positive optional prices are invalid
        df.loc[df[c] <= 0, c] = np.nan
    report["negative_volume"] = int((df["Volume"] < 0).sum())
    df.loc[df["Volume"] < 0, "Volume"] = np.nan
    report["inconsistent_high_low"] = int((df["High"] < df["Low"]).sum())
    df = df[~(df["High"] < df["Low"])]

    report["duplicates"] = int(df.duplicated(subset="Date", keep="last").sum())
    df = df.drop_duplicates(subset="Date", keep="last").sort_values("Date").reset_index(drop=True)

    # Optional columns: where a column has some real values, gaps are filled with a valid candle body
    # (Open->Close, High->max(Open,Close), Low->min(Open,Close)); an entirely empty column stays empty.
    if df["Open"].notna().any():
        n = int(df["Open"].isna().sum()); report["missing_filled"] += n
        df["Open"] = df["Open"].fillna(df["Close"])
    body_hi, body_lo = df[["Open", "Close"]].max(axis=1), df[["Open", "Close"]].min(axis=1)
    for c, fill in (("High", body_hi), ("Low", body_lo)):
        if df[c].notna().any():
            report["missing_filled"] += int(df[c].isna().sum())
            df[c] = df[c].fillna(fill)
    report["rows_out"] = int(len(df))
    if len(df) < MIN_ROWS:
        raise DataError(f"Only {len(df)} valid rows remain; at least {MIN_ROWS} are needed.")
    return df, report
