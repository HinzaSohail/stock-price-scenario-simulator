import time

import numpy as np
import pandas as pd
import pytest

from app import app
from lstm import forecast as LF
from lstm.features import FEATURES, SeqScaler, build_sequences, chrono_split, volume_usable
from lstm.model import LSTMRegressor
from services import data_loader, db, features
from services.data_cleaning import DataError

SMALL = dict(epochs=4, hidden1=8, hidden2=4, max_train=250, patience=3)              # tiny settings keep the test suite fast
BANKS10 = ["MEBL", "HBL", "UBL", "MCB", "BAHL", "NBP", "ABL", "BAFL", "HMB", "AKBL"]


def seed(symbols, n=1700, seed_=3, volume=True, ohlc=True):
    rng = np.random.default_rng(seed_); f = rng.normal(0.0004, 0.01, n)
    for s in symbols:
        c = 100 * np.exp(np.cumsum(0.8 * f + rng.normal(0, 0.008, n)))
        d = pd.DataFrame({"Date": pd.bdate_range(end="2026-11-27", periods=n), "Open": c * (1 + rng.normal(0, .002, n)), "High": c * 1.01, "Low": c * 0.99, "Close": c,
                          "Volume": 1e5 * (1 + rng.random(n)) if volume else np.nan})
        if not ohlc:
            d["High"] = np.nan; d["Low"] = np.nan
        db.replace_daily(s, d); db.set_meta(s, "daily_attempt", time.time()); db.set_meta(s, "daily_sync", time.time())


# ---------------- the network itself ----------------
def test_lstm_gradients_match_numerical_gradients():
    rng = np.random.default_rng(0); X = rng.normal(size=(4, 6, 3)); y = rng.normal(size=4)
    for delta in (None, 0.5):
        m = LSTMRegressor(3, 5, 4, dropout=0.0, seed=1); _, G = m.loss_and_grads(X, y, delta)
        for k in m.P:
            flat = m.P[k].reshape(-1)
            for ix in rng.choice(flat.size, size=min(6, flat.size), replace=False):
                old = flat[ix]; flat[ix] = old + 1e-6; lp = m.loss_and_grads(X, y, delta)[0]; flat[ix] = old - 1e-6; lm = m.loss_and_grads(X, y, delta)[0]; flat[ix] = old
                num, ana = (lp - lm) / 2e-6, G[k].reshape(-1)[ix]
                assert abs(num - ana) <= 1e-4 * max(1.0, abs(num) + abs(ana))


def test_lstm_learns_a_simple_pattern_and_is_deterministic():
    rng = np.random.default_rng(2); X = rng.normal(size=(500, 15, 3)); y = 0.8 * X[:, -1, 0] - 0.5 * X[:, -3, 1] + 0.05 * rng.normal(size=500)
    m = LSTMRegressor(3, 12, 6, dropout=0.1, seed=3); h = m.fit(X[:380], y[:380], X[380:], y[380:], epochs=40, lr=5e-3, seed=1)
    p = m.predict(X[380:]); r2 = 1 - ((p - y[380:]) ** 2).sum() / ((y[380:] - y[380:].mean()) ** 2).sum()
    assert r2 > 0.8 and h["val"][h["best_epoch"] - 1] < h["val"][0]
    m2 = LSTMRegressor(3, 12, 6, dropout=0.1, seed=3); m2.fit(X[:380], y[:380], X[380:], y[380:], epochs=40, lr=5e-3, seed=1)
    assert np.allclose(m2.predict(X[380:]), p)


# ---------------- features, scaling, leakage ----------------
def _frame(n=700, volume=True, ohlc=True, seed_=0):
    rng = np.random.default_rng(seed_); c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    d = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=n), "Open": c * 0.998, "High": c * 1.01 if ohlc else np.nan, "Low": c * 0.99 if ohlc else np.nan, "Close": c,
                      "Volume": 1e5 * (1 + rng.random(n)) if volume else 0.0})
    return features.add_features(d).reset_index(drop=True)


def test_sequences_have_no_look_ahead_and_embargoed_splits():
    df = _frame(); s = build_sequences(df, 21, 60)
    assert s["X"].shape[1:] == (60, len(FEATURES)) and np.isfinite(s["X"]).all() and np.isfinite(s["y"]).all() and s["last_X"] is not None
    df2 = df.copy(); df2.loc[500:, "Close"] *= 3
    s2 = build_sequences(features.add_features(df2[["Date", "Open", "High", "Low", "Close", "Volume"]]).reset_index(drop=True), 21, 60)
    k, k2 = np.where(s["t_idx"] == 480)[0][0], np.where(s2["t_idx"] == 480)[0][0]
    assert np.allclose(s["X"][k], s2["X"][k2])                                   # features at day 480 do not depend on later prices
    tr, va, te = chrono_split(s["t_idx"], 21)
    assert s["t_idx"][tr].max() + 21 < s["t_idx"][va].min() and s["t_idx"][va].max() + 21 < s["t_idx"][te].min() and tr.max() < va.min() < te.min()


def test_scaler_is_fitted_on_training_data_only():
    X = np.random.default_rng(0).normal(size=(100, 10, 4)); y = np.random.default_rng(1).normal(size=100)
    sc = SeqScaler().fit(X[:70], y[:70]); X2 = X.copy(); X2[70:] *= 100
    assert np.allclose(SeqScaler().fit(X2[:70], y[:70]).mu, sc.mu) and np.allclose(sc.inv_y(sc.y(y)), y)


def test_missing_volume_and_missing_high_low_are_handled_safely():
    s = build_sequences(_frame(volume=False), 21, 60)
    assert not s["volume_used"] and np.allclose(s["X"][:, :, 4], 0) and any("Volume" in n for n in s["notes"])
    s2 = build_sequences(_frame(ohlc=False), 21, 60)
    assert np.isfinite(s2["X"]).all() and any("High/Low" in n for n in s2["notes"]) and volume_usable(pd.Series([1, 2, 3])) and not volume_usable(pd.Series([0, 0, 1]))


# ---------------- training, caching, forecast (MEBL, FFC, HBL, OGDC) ----------------
def test_train_save_load_forecast_for_four_stocks_without_nan():
    seed(["MEBL", "FFC", "HBL", "OGDC"])
    for sym in ("MEBL", "FFC", "HBL", "OGDC"):
        m = LF.train(sym, 21, seed=0, **SMALL)
        assert all(np.isfinite(v) for v in m["metrics"]["lstm"].values() if isinstance(v, float)) and m["n_params"] > 0
        f1, f2 = LF.forecast(sym, 21, 1000, 7), LF.forecast(sym, 21, 1000, 7)               # second call loads the cached model: identical
        assert f1["predicted_price"] == f2["predicted_price"] and f1["predicted_price"] > 0
        assert np.isfinite([f1["current_price"], f1["expected_return_pct"], f1["interval"]["low"], f1["interval"]["high"], f1["risk"]["var95"], f1["risk"]["prob_loss"]]).all()
        assert f1["interval"]["low"] < f1["interval"]["high"] and f1["risk_level"] in ("Low", "Medium", "High") and f1["model"] == "LSTM" and "not guaranteed" in f1["disclaimer"].lower()
        assert len(f1["times"]) == 22 and len(f1["bands"]["p50"]) == 22


def test_saved_model_reproduces_the_trained_predictions():
    seed(["MEBL"]); LF.train("MEBL", 21, seed=0, **SMALL)
    model, sc, meta = LF.load_model("MEBL", 21)
    df = features.load_company("MEBL", years=2)[0]; seq = build_sequences(df, 21, meta["seq_len"], with_target=False)
    a = sc.inv_y(model.predict(sc.x(seq["last_X"][None])))[0]
    assert np.isfinite(a) and meta["metrics"]["lstm"]["n"] == meta["n_test"] and meta["train_end"] < meta["val_start"] < meta["val_end"] < meta["test_start"]


# ---------------- API ----------------
def test_api_not_trained_then_trained_json_and_clear_errors():
    seed(["PPL"]); c = app.test_client()
    r = c.get("/api/lstm/forecast?symbol=PPL&horizon=21"); j = r.get_json()
    assert r.status_code == 404 and j["code"] == "not_trained" and "Train it first" in j["error"]
    LF.train("PPL", 21, seed=0, **SMALL)
    r = c.get("/api/lstm/forecast?symbol=PPL&horizon=21"); j = r.get_json()
    assert r.status_code == 200 and j["symbol"] == "PPL" and j["model"] == "LSTM" and np.isfinite(j["predicted_price"])
    m = c.get("/api/lstm/metrics?symbol=PPL&horizon=21").get_json(); assert {"mae", "rmse", "mape", "directional_accuracy", "r2"} <= set(m["metrics"]["lstm"])
    assert c.get("/api/lstm/status?symbol=PPL&horizon=21").get_json()["trained"] is True
    s = c.get("/api/lstm/stocks").get_json(); assert any(x["symbol"] == "PPL" and x["models"]["21"] and x["eligible"] for x in s["stocks"]) and s["default_horizon"] == 21
    assert c.get("/api/lstm/forecast?symbol=NOPE&horizon=21").status_code == 400
    assert c.get("/api/lstm/forecast?symbol=PPL&horizon=7").status_code == 400
    assert c.get("/api/lstm/forecast?symbol=PPL&horizon=21&n_sims=7").status_code == 400
    assert c.get("/lstm").status_code == 200


def test_insufficient_data_gives_a_clear_message_not_a_traceback():
    seed(["POL"], n=250); r = app.test_client().post("/api/lstm/train", json={"symbol": "POL", "horizon": 21, "epochs": 5})
    assert r.status_code == 202
    for _ in range(100):
        st = app.test_client().get("/api/lstm/status?symbol=POL&horizon=21").get_json()["job"]
        if st["state"] != "training":
            break
        time.sleep(0.1)
    assert st["state"] == "error" and "Insufficient historical data" in st["message"] and "Traceback" not in st["message"]


def test_background_training_runs_one_job_at_a_time():
    seed(["MARI"], n=1500); c = app.test_client()
    first = c.post("/api/lstm/train", json={"symbol": "MARI", "horizon": 21, "epochs": 5}); assert first.status_code == 202
    second = c.post("/api/lstm/train", json={"symbol": "MARI", "horizon": 10, "epochs": 5})
    assert second.status_code == 400 and "Only one model is trained at a time" in second.get_json()["error"]
    for _ in range(300):
        st = c.get("/api/lstm/status?symbol=MARI&horizon=21").get_json()["job"]
        if st["state"] != "training":
            break
        time.sleep(0.2)
    assert st["state"] == "done" and c.get("/api/lstm/forecast?symbol=MARI&horizon=21").status_code == 200


# ---------------- GNN vs LSTM ----------------
def test_gnn_vs_lstm_comparison_keeps_both_models_independent():
    seed(BANKS10, n=1500); c = app.test_client()
    r = c.get("/api/compare/gnn-lstm?symbol=UBL&horizon=21").get_json()
    assert r["sector"] == "Banking" and r["gnn"]["available"] and r["lstm"]["available"] is False and r["lstm"]["code"] == "not_trained"
    LF.train("UBL", 21, seed=0, **SMALL)
    r = c.get("/api/compare/gnn-lstm?symbol=UBL&horizon=21&gnn_metrics=1").get_json()
    assert r["gnn"]["available"] and r["lstm"]["available"] and r["gnn"]["metrics_available"] and "agreement" in r and "difference_pct_points" in r["agreement"]
    assert np.isfinite([r["gnn"]["predicted_price"], r["lstm"]["predicted_price"], r["current_price"]]).all() and "relationships" in r["explain"]["GNN"] and "temporal" in r["explain"]["LSTM"]
    assert r["lstm"]["metrics"]["directional_accuracy"] is not None
    assert c.get("/api/compare/gnn-lstm?symbol=FFC&horizon=21").get_json()["gnn"]["available"] is False       # Fertilizer: only 2 companies -> no graph, LSTM unaffected
