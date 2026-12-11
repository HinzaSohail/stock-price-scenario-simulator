"""Train -> save -> load -> forecast for the LSTM. A model is trained once (command line or background job), stored as small files in
data/lstm_models/ (about 40 KB each) and then only LOADED to forecast, so opening the page never trains anything.
Only one model can be training at a time (protects the memory of a small server)."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.stats import norm

from gnn.dataset import HORIZON
from gnn.forecast import DISCLAIMER, risk_level
from lstm.features import FEATURES, MIN_ROWS, SEQ_LEN, SeqScaler, build_sequences, chrono_split
from lstm.metrics import regression_metrics
from lstm.model import LSTMRegressor
from models.monte_carlo import ALLOWED_SIM_COUNTS, percentile_bands, run_monte_carlo, summarize_final_prices
from models.risk_analysis import max_drawdown, risk_report
from services import bars as B
from services import data_loader, features
from services.data_cleaning import DataError
from services.stock_analysis import analyze

ALLOWED_HORIZONS = (5, 10, 21)
STALE_DAYS = 60
DEFAULTS = dict(years=6, seq_len=SEQ_LEN, hidden1=32, hidden2=16, dropout=0.2, epochs=30, batch_size=32, lr=3e-3, patience=6,
                max_train=900, max_seconds=240, seed=0)
_lock = threading.Lock()
JOBS: dict = {}


class ModelNotTrained(DataError):
    """No trained LSTM exists yet for this stock and horizon (the API turns this into code 'not_trained')."""


def model_dir() -> Path:
    d = Path(os.environ.get("SPSS_LSTM_DIR") or Path(__file__).resolve().parent.parent / "data" / "lstm_models")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _paths(symbol: str, horizon: int):
    d = model_dir(); return d / f"{symbol}_h{horizon}.npz", d / f"{symbol}_h{horizon}.json"


def _check(symbol: str, horizon: int):
    symbol = str(symbol).upper()
    data_loader._find_stock(symbol)                                   # raises DataError for an unknown symbol
    if horizon not in ALLOWED_HORIZONS:
        raise DataError(f"Horizon must be one of {list(ALLOWED_HORIZONS)} trading days (21 = next month).")
    return symbol


def _thin(idx, cap):
    return idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).astype(int)]


def train(symbol: str, horizon: int = HORIZON, progress: Optional[Callable] = None, **cfg) -> dict:
    """Chronological training with early stopping; honest test metrics; saves model + metadata. Returns the metadata."""
    symbol = _check(symbol, horizon); c = {**DEFAULTS, **cfg}
    df, rep = features.load_company(symbol, years=c["years"])                      # existing loader + cleaning (database only)
    if len(df) < MIN_ROWS:
        raise DataError(f"Insufficient historical data for LSTM training: {symbol} has {len(df)} usable days in the last {c['years']} years (need at least {MIN_ROWS}).")
    seq = build_sequences(df, horizon, c["seq_len"])
    if len(seq["X"]) < 250:
        raise DataError(f"Insufficient historical data for LSTM training: only {len(seq['X'])} complete sequences (need 250). Missing values were not filled.")
    tr, va, te = chrono_split(seq["t_idx"], horizon)
    if len(tr) < 120 or len(va) < 30 or len(te) < 30:
        raise DataError("Insufficient historical data: not enough rows for separate training, validation and test periods.")
    sc = SeqScaler().fit(seq["X"][tr], seq["y"][tr])                               # scaler sees TRAINING data only
    X, y = sc.x(seq["X"]), sc.y(seq["y"])
    trs = _thin(tr, c["max_train"])                                                # cap the training set (memory/time), keep chronological order
    model = LSTMRegressor(len(FEATURES), c["hidden1"], c["hidden2"], c["dropout"], seed=c["seed"])
    hist = model.fit(X[trs], y[trs], X[va], y[va], epochs=c["epochs"], batch_size=c["batch_size"], lr=c["lr"], patience=c["patience"],
                     seed=c["seed"], max_seconds=c["max_seconds"], on_epoch=(lambda e, a, b: progress(e, c["epochs"], a, b)) if progress else None)
    pv, pt = sc.inv_y(model.predict(X[va])), sc.inv_y(model.predict(X[te]))
    if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
        raise DataError("LSTM training produced invalid (non-finite) values; the model was not saved.")
    resid = seq["y"][va] - pv
    close_te = seq["close_t"][te]; yt = seq["y"][te]
    m = lambda r: regression_metrics(close_te * np.exp(yt), close_te * np.exp(r), yt, r)
    metrics = {"lstm": m(pt), "naive_no_change": m(np.zeros_like(yt)), "historical_mean": m(np.full_like(yt, seq["y"][tr].mean()))}
    show = np.linspace(0, len(te) - 1, min(120, len(te))).astype(int)
    d = lambda i: str(seq["dates"][i])[:10]
    meta = {"symbol": symbol, "name": rep["name"], "horizon_days": horizon, "model": "LSTM", "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_first": rep["first"], "data_last": rep["last"], "years": c["years"], "features": FEATURES, "seq_len": c["seq_len"], "volume_used": seq["volume_used"], "notes": seq["notes"],
            "hyper": {k: c[k] for k in ("hidden1", "hidden2", "dropout", "epochs", "batch_size", "lr", "patience", "max_train")}, "n_params": model.n_params(),
            "n_sequences": int(len(seq["X"])), "n_train": int(len(tr)), "n_train_used": int(len(trs)), "n_val": int(len(va)), "n_test": int(len(te)),
            "train_end": d(tr[-1]), "val_start": d(va[0]), "val_end": d(va[-1]), "test_start": d(te[0]), "test_end": d(te[-1]),
            "test_independent_months": round(len(te) / horizon, 1),
            "epochs_run": hist["epochs_run"], "best_epoch": hist["best_epoch"], "seconds": hist["seconds"],
            "loss": {"train": [round(float(v), 5) for v in hist["train"]], "val": [None if v is None else round(float(v), 5) for v in hist["val"]]},
            "resid": {"q05": float(np.percentile(resid, 5)), "q95": float(np.percentile(resid, 95)), "std": float(max(np.std(resid), 1e-4))},
            "metrics": metrics, "test_series": {"dates": [d(i) for i in show], "actual_return_pct": [round(float(yt[i]) * 100, 3) for i in show], "predicted_return_pct": [round(float(pt[i]) * 100, 3) for i in show]}}
    npz, js = _paths(symbol, horizon)
    np.savez_compressed(npz, **model.state(), **sc.state()); js.write_text(json.dumps(meta))
    return meta


def load_model(symbol: str, horizon: int = HORIZON):
    symbol = _check(symbol, horizon); npz, js = _paths(symbol, horizon)
    if not (npz.exists() and js.exists()):
        raise ModelNotTrained(f"No trained LSTM for {symbol} ({horizon} trading days) yet. Train it first: python manage.py lstm train {symbol}  (or use the Train button).")
    st = np.load(npz, allow_pickle=False)
    return LSTMRegressor.from_state(st), SeqScaler.from_state(st), json.loads(js.read_text())


def model_status(symbol: str, horizon: int = HORIZON) -> dict:
    symbol = _check(symbol, horizon); _, js = _paths(symbol, horizon); job = JOBS.get((symbol, horizon))
    out = {"symbol": symbol, "horizon_days": horizon, "trained": js.exists(), "job": job}
    if js.exists():
        meta = json.loads(js.read_text()); age = (datetime.now(timezone.utc) - datetime.fromisoformat(meta["trained_at"])).days
        out.update(trained_at=meta["trained_at"], age_days=age, stale=age > STALE_DAYS, data_last=meta["data_last"])
    return out


def forecast(symbol: str, horizon: int = HORIZON, n_sims: int = 1000, seed: int = 42) -> dict:
    """Next-`horizon` forecast with a CACHED model (never trains here). Includes a Monte Carlo cone built from the LSTM drift."""
    if n_sims not in ALLOWED_SIM_COUNTS:
        raise DataError(f"Number of simulations must be one of {list(ALLOWED_SIM_COUNTS)}.")
    model, sc, meta = load_model(symbol, horizon); symbol = str(symbol).upper()
    df, rep = features.load_company(symbol, years=2)                               # only the recent rows are needed
    seq = build_sequences(df, horizon, meta["seq_len"], with_target=False)
    if seq["last_X"] is None:
        raise DataError(f"The latest rows of {symbol} have missing values, so no forecast window could be built. Run: python manage.py sync {symbol}")
    r_hat = float(sc.inv_y(model.predict(sc.x(seq["last_X"][None])))[0])
    if not np.isfinite(r_hat):
        raise DataError("The model returned an invalid value. Retrain it: python manage.py lstm train " + symbol)
    t = seq["last_t"]; s0 = float(df["Close"].iloc[t]); last = df["Date"].iloc[t]; T = horizon / 252.0
    st = analyze(df.tail(252)); sigma = st["gbm_sigma"]
    paths = run_monte_carlo(s0, r_hat / T + 0.5 * sigma ** 2, sigma, horizon, n_sims, seed)      # drift whose mean log growth equals the LSTM forecast
    sm, bands, rk = summarize_final_prices(paths), percentile_bands(paths), risk_report(paths[:, -1], s0); lv = rk["levels"]
    q05, q95 = meta["resid"]["q05"], meta["resid"]["q95"]; age = (datetime.now(timezone.utc) - datetime.fromisoformat(meta["trained_at"])).days
    warnings = list(meta["notes"])
    if age > STALE_DAYS:
        warnings.append(f"This model was trained {age} days ago. Retraining is recommended: python manage.py lstm train {symbol}")
    full = features.load_company(symbol, years=5)[0]
    return {"symbol": symbol, "name": rep["name"], "model": "LSTM", "horizon_days": horizon, "origin_date": str(last.date()), "current_price": s0,
            "predicted_price": float(s0 * np.exp(r_hat)), "expected_return_pct": float((np.exp(r_hat) - 1) * 100), "log_return": r_hat,
            "interval": {"low": float(s0 * np.exp(r_hat + q05)), "high": float(s0 * np.exp(r_hat + q95)), "basis": "5th-95th percentile of out-of-sample validation errors"},
            "risk_level": risk_level(sigma), "risk": {"prob_loss": rk["prob_loss"] * 100, "var95": lv["95"]["var_pct"], "es95": lv["95"]["es_pct"], "var99": lv["99"]["var_pct"],
                                                        "es99": lv["99"]["es_pct"], "volatility": sigma * 100, "max_drawdown": max_drawdown(full["Close"].values) * 100},
            "mc": {**sm["percentiles"], "mean": sm["mean"]}, "bands": bands, "times": B.future_times(last, "1D", horizon),
            "history": {"dates": [d.strftime("%Y-%m-%d") for d in df["Date"].iloc[-130:]], "close": [round(float(v), 4) for v in df["Close"].iloc[-130:]]},
            "metrics": meta["metrics"], "training": {k: meta[k] for k in ("trained_at", "data_first", "data_last", "n_sequences", "n_train", "n_val", "n_test", "train_end", "val_start", "val_end",
                                                                          "test_start", "test_end", "test_independent_months", "epochs_run", "best_epoch", "seconds", "n_params", "hyper", "features", "seq_len", "loss", "test_series")},
            "model_age_days": age, "stale": age > STALE_DAYS, "warnings": warnings, "disclaimer": DISCLAIMER}


# ---------------- background training (one at a time) ----------------
def start_training(symbol: str, horizon: int = HORIZON, **cfg) -> dict:
    symbol = _check(symbol, horizon); c = {**DEFAULTS, **cfg}
    if not _lock.acquire(blocking=False):
        raise DataError("Another LSTM model is being trained right now. Only one model is trained at a time to protect the server memory; try again in a minute.")
    key = (symbol, horizon); JOBS[key] = {"state": "training", "epoch": 0, "epochs": c["epochs"], "train_loss": None, "val_loss": None, "started": time.time(), "message": "Preparing data..."}

    def cb(e, n, tr, va):
        JOBS[key].update(epoch=e, epochs=n, train_loss=round(tr, 5), val_loss=None if va is None else round(va, 5), message=f"Epoch {e} of {n}")

    def run():
        try:
            meta = train(symbol, horizon, progress=cb, **cfg); JOBS[key].update(state="done", message="Training finished.", best_epoch=meta["best_epoch"], seconds=meta["seconds"])
        except DataError as e:
            JOBS[key].update(state="error", message=str(e))
        except Exception as e:                                           # never leak a traceback to the UI
            JOBS[key].update(state="error", message=f"Training failed: {type(e).__name__}")
        finally:
            _lock.release()
    threading.Thread(target=run, daemon=True, name=f"lstm-{symbol}").start()
    return JOBS[key]


def list_models() -> list:
    out = []
    for js in sorted(model_dir().glob("*_h*.json")):
        m = json.loads(js.read_text()); out.append({k: m[k] for k in ("symbol", "horizon_days", "trained_at", "data_last", "epochs_run", "n_params")} | {"directional_accuracy": m["metrics"]["lstm"]["directional_accuracy"], "mape": m["metrics"]["lstm"]["mape"]})
    return out
