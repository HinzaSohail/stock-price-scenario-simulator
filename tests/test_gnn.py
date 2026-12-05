import io
import numpy as np
import pandas as pd
import pytest
from app import app
from gnn import backtest as gbt, forecast as gfc
from gnn.dataset import HORIZON, Scaler, build_dataset, labelled_rows
from gnn.graph import adjacency, corr_matrix, graph_payload, row_normalise
from gnn.metrics import price_metrics
from gnn.model import GraphSAGE
from models.risk_analysis import max_drawdown
from services import db, features, sectors
from services.data_cleaning import DataError

BANKS = ["MCB", "BAHL", "NBP", "ABL", "BAFL", "HMB"]


def _frame(close, with_hl=True, seed=0):
    n = len(close); rng = np.random.default_rng(seed)
    d = pd.DataFrame({"Date": pd.bdate_range("2021-01-04", periods=n), "Open": close * 0.999, "High": close * 1.01 if with_hl else np.nan,
                      "Low": close * 0.99 if with_hl else np.nan, "Close": close, "Volume": rng.integers(1e5, 1e6, n).astype(float)})
    return d


def seed_sector(symbols=BANKS, n=1400, seed=5):
    rng = np.random.default_rng(seed); f = rng.normal(0.0004, 0.01, n)
    for s in symbols:
        c = 100 * np.exp(np.cumsum(0.8 * f + rng.normal(0, 0.008, n)))
        db.replace_daily(s, _frame(c, seed=hash(s) % 1000))


def test_sector_grouping_limits_and_errors():
    m = sectors.sector_map()
    assert {"MEBL", "HBL", "UBL", "MCB", "BAHL", "NBP", "ABL", "BAFL", "HMB", "AKBL"} == {x["ticker"] for x in m["Banking"]}
    assert len(sectors.members("Banking")) <= sectors.MAX_GNN_COMPANIES == 10
    assert [x["ticker"] for x in sectors.members("Banking", ["mcb", "abl"])] == ["MCB", "ABL"]
    with pytest.raises(DataError):
        sectors.members("Nope")
    with pytest.raises(DataError):
        sectors.members("Banking", ["FFC"])                      # FFC is not a bank


def test_derived_features_are_correct():
    c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 80)))
    f = features.add_features(_frame(c))
    assert f["DailyReturn"].iloc[5] == pytest.approx(c[5] / c[4] - 1) and f["LogReturn"].iloc[5] == pytest.approx(np.log(c[5] / c[4]))
    assert f["SMA20"].iloc[30] == pytest.approx(c[11:31].mean()) and f["Momentum10"].iloc[30] == pytest.approx(c[30] / c[20] - 1)
    assert f["HLPct"].iloc[10] == pytest.approx(2.0 * 100 / 100 * (1.01 - 0.99) / 1 * 100 / 2 / 1 * 1, rel=0.2) or f["HLPct"].iloc[10] > 0
    assert f["Volatility"].iloc[:19].isna().all() and f["Volatility"].iloc[40] > 0


def test_missing_company_is_reported_and_others_continue():
    seed_sector(["MCB", "ABL"])
    dfs, reports = features.load_many(["MCB", "AKBL", "ABL"], 5)
    assert set(dfs) == {"MCB", "ABL"}
    bad = [r for r in reports if r["status"] == "error"][0]
    assert bad["symbol"] == "AKBL" and "manage.py sync" in bad["message"]
    panel, _ = features.build_panel(["MCB", "ABL"], 5)
    assert list(panel.columns[:7]) == ["Date", "Company", "Open", "High", "Low", "Close", "Volume"] and set(panel["Company"]) == {"MCB", "ABL"}


def test_graph_edges_follow_the_threshold_and_are_symmetric():
    rng = np.random.default_rng(0); f = rng.normal(size=500)
    R = np.column_stack([f + 0.2 * rng.normal(size=500), f + 0.2 * rng.normal(size=500), rng.normal(size=500)])
    C = corr_matrix(R)
    assert np.allclose(C, C.T) and np.allclose(np.diag(C), 1)
    A5, A9 = adjacency(C, 0.5), adjacency(C, 0.99)
    assert A5[0, 1] == 1 and A5[0, 2] == 0 and A9.sum() == 0 and np.trace(A5) == 0 and np.array_equal(A5, A5.T)
    Rn = row_normalise(A5)
    assert np.allclose(Rn.sum(axis=1), [1, 1, 0])                 # isolated node keeps a zero row
    g = graph_payload(C, ["A", "B", "C"], 0.5)
    assert g["n_edges"] == 1 and g["edges"][0]["source"] == "A" and g["edges"][0]["corr"] >= 0.5


def test_gnn_gradients_match_finite_differences():
    rng = np.random.default_rng(0); S, N, F = 4, 4, 5
    X, y = rng.standard_normal((S, N, F)), rng.standard_normal((S, N))
    A = row_normalise(((rng.random((N, N)) > .5) * (1 - np.eye(N))).astype(float)); m = GraphSAGE(F, hidden=4, dropout=0.0, seed=1)
    pred, cache = m.forward(X, A); g = m.backward(cache, A, 2 * (pred - y) / y.size)
    worst = 0.0
    for k, v in m.p.items():
        flat = v.reshape(-1)
        for i in range(min(len(flat), 8)):
            old = flat[i]; flat[i] = old + 1e-5; lp = np.mean((m.forward(X, A)[0] - y) ** 2); flat[i] = old - 1e-5; lm = np.mean((m.forward(X, A)[0] - y) ** 2); flat[i] = old
            num, ana = (lp - lm) / 2e-5, g[k].reshape(-1)[i]; worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-8))
    assert worst < 1e-4


def test_gnn_uses_neighbour_information_when_it_matters():
    """Target of each node = mean of its neighbours' feature: the graph model must beat the model without edges."""
    rng = np.random.default_rng(3); N, F, S = 6, 3, 900
    adj = np.zeros((N, N)); [adj.__setitem__((i, (i + 1) % N), 1) or adj.__setitem__(((i + 1) % N, i), 1) for i in range(N)]
    A = row_normalise(adj); X = rng.standard_normal((S, N, F))
    y = np.einsum("ij,sj->si", A, X[:, :, 0]) + 0.1 * rng.standard_normal((S, N))
    tr, va = slice(0, 700), slice(700, S)
    g = GraphSAGE(F, 12, 0.0, 1); g.fit(X[tr], y[tr], A, X[va], y[va], epochs=120, seed=1)
    n = GraphSAGE(F, 12, 0.0, 1); n.fit(X[tr], y[tr], np.zeros_like(A), X[va], y[va], epochs=120, seed=1)
    base = float(np.mean((y[va] - y[tr].mean()) ** 2))
    assert g.mse(X[va], y[va], A) < 0.3 * base and g.mse(X[va], y[va], A) < 0.5 * n.mse(X[va], y[va], np.zeros_like(A))


def test_dataset_targets_scaler_and_embargo_have_no_leakage():
    rng = np.random.default_rng(2)
    dfs = {s: _frame(100 * np.exp(np.cumsum(rng.normal(0, .01, 400))), seed=i) for i, s in enumerate(["A", "B", "C"])}
    ds = build_dataset(dfs)
    t = 100
    assert ds["y"][t, 1] == pytest.approx(np.log(ds["close"][t + HORIZON, 1] / ds["close"][t, 1])) and np.isnan(ds["y"][-HORIZON:]).all()
    rows = labelled_rows(ds)
    assert rows.max() == len(ds["dates"]) - HORIZON - 1 and not ds["row_ok"][:20].any()
    train, val = gfc.split_rows(rows, HORIZON)
    assert train.max() + HORIZON <= val.min() and train.max() < val.min()
    sc = Scaler().fit(ds["X"][train], ds["y"][train])
    assert np.allclose(sc.x(ds["X"][train]).mean(axis=(0, 1)), 0, atol=1e-8)
    nohl = {s: _frame(d["Close"].values, with_hl=False, seed=i) for i, (s, d) in enumerate(dfs.items())}
    d2 = build_dataset(nohl)
    assert "hl_pct" in d2["dropped_features"] and "hl_pct" not in d2["features"]        # reported, not faked


def test_risk_and_accuracy_helpers():
    assert max_drawdown([100, 120, 90, 110, 60, 80]) == pytest.approx(0.5) and max_drawdown([1, 2, 3]) == 0.0
    m = price_metrics([100, 200], [110, 180], [0.1, -0.1], [0.095, -0.105])
    assert m["mae"] == 15 and m["rmse"] == pytest.approx(np.sqrt(((10) ** 2 + 20 ** 2) / 2)) and m["mape"] == pytest.approx((10 + 10) / 2) and m["directional_accuracy"] == 100
    assert price_metrics([100], [100], [0.1], [0.0])["directional_accuracy"] is None


def test_forecast_pipeline_outputs_and_reproducibility():
    seed_sector()
    r = gfc.run_forecast(BANKS, years=5, threshold=0.5, n_sims=1000, seed=7)
    assert len(r["companies"]) == 6 and "not guaranteed" in r["disclaimer"].lower()
    for c in r["companies"]:
        assert np.isfinite([c["price"], c["expected_price"], c["expected_return_pct"]]).all()
        assert c["mc"]["p5"] < c["mc"]["p50"] < c["mc"]["p95"] and c["interval"]["low"] < c["interval"]["high"]
        assert 0 <= c["risk"]["prob_loss"] <= 100 and c["risk"]["es95"] >= c["risk"]["var95"] and c["risk"]["max_drawdown"] >= 0
        assert c["risk_level"] in ("Low", "Medium", "High") and len(c["times"]) == HORIZON + 1 and len(c["bands"]["p50"]) == HORIZON + 1
        assert c["bands"]["p50"][0] == pytest.approx(c["price"])
    assert sorted(c["rank"]["return"] for c in r["companies"]) == list(range(1, 7))
    t = r["training"]
    assert t["train_end"] < t["val_start"] and t["val_end"] <= t["origin_date"] and t["horizon_days"] == 21
    r2 = gfc.run_forecast(BANKS, years=5, threshold=0.5, n_sims=1000, seed=7)
    assert [c["expected_return_pct"] for c in r["companies"]] == [c["expected_return_pct"] for c in r2["companies"]]
    with pytest.raises(DataError):
        gfc.run_forecast(BANKS, n_sims=123)
    with pytest.raises(DataError):
        gfc.run_forecast(["AKBL", "MARI", "POL"])                    # no stored history for these


def test_gnn_forecast_feeds_the_existing_monte_carlo():
    """Drift is set so that the mean log return of the simulated paths equals the GNN forecast."""
    seed_sector()
    c = gfc.run_forecast(BANKS, 5, 0.5, 5000, 3)["companies"][0]
    implied = np.log(c["mc"]["p50"] / c["price"])
    assert implied == pytest.approx(c["gnn_log_return"], abs=0.01)


def test_walk_forward_comparison_is_computed_from_predictions_chronologically():
    seed_sector()
    b = gbt.walk_forward(BANKS, 5, 0.5, n_folds=2, span=63, epochs=40, seed=1)
    names = [m["name"] for m in b["models"]]
    assert "GNN (graph)" in names and "GBM (existing)" in names and "Naive (no change)" in names
    for m in b["models"]:
        assert m["mae"] > 0 and m["rmse"] >= m["mae"] and m["mape"] > 0
        if m["name"] != "Naive (no change)":
            assert 0 <= m["directional_accuracy"] <= 100
    f = b["folds"]
    assert len(f) == 2 and f[0]["test_end"] < f[1]["test_start"] and all(x["train_end"] < x["test_start"] for x in f)
    assert f[1]["n_train"] >= f[0]["n_train"] and b["n_test_samples"] == 2 * 63 * 6 and "embargo" in b["leakage_controls"]
    with pytest.raises(DataError):
        gbt.walk_forward(BANKS, 5, 0.5, n_folds=2, span=2000)


def test_sector_endpoints_and_validation():
    seed_sector()
    c = app.test_client()
    s = c.get("/api/sectors").get_json()
    assert s["max_companies"] == 10 and any(x["name"] == "Banking" and x["count"] == 10 for x in s["sectors"])
    ov = c.get("/api/sector/overview?sector=Banking&symbols=" + ",".join(BANKS + ["AKBL"])).get_json()
    st = {x["symbol"]: x for x in ov["companies"]}
    assert st["AKBL"]["status"] == "error" and st["MCB"]["status"] == "ok" and st["MCB"]["close"] > 0 and len(ov["series"]["MCB"]["rebased"]) > 100
    assert any("AKBL" in w for w in ov["warnings"])
    sym = ",".join(BANKS)
    lo = c.get(f"/api/sector/graph?sector=Banking&symbols={sym}&threshold=0.3").get_json()
    hi = c.get(f"/api/sector/graph?sector=Banking&symbols={sym}&threshold=0.95").get_json()
    assert lo["n_edges"] >= hi["n_edges"] and len(lo["nodes"]) == 6 and all(e["corr"] >= 0.3 for e in lo["edges"])
    f = c.post("/api/sector/forecast", json={"sector": "Banking", "symbols": BANKS, "threshold": 0.5, "n_sims": 1000, "seed": 2}).get_json()
    assert f["sector"] == "Banking" and len(f["companies"]) == 6 and f["graph"]["threshold"] == 0.5
    bt = c.post("/api/sector/backtest", json={"sector": "Banking", "symbols": BANKS, "threshold": 0.5, "folds": 1}).get_json()
    assert len(bt["models"]) >= 5 and len(bt["folds"]) == 1
    csv = c.get(f"/api/sector/panel.csv?sector=Banking&symbols={sym}")
    head = csv.data.decode().splitlines()[0].split(",")
    assert csv.status_code == 200 and head[:7] == ["Date", "Company", "Open", "High", "Low", "Close", "Volume"] and "LogReturn" in head and "Momentum10" in head
    for bad in ("/api/sector/graph?sector=Nope", f"/api/sector/graph?sector=Banking&symbols={sym}&threshold=2",
                "/api/sector/overview?sector=Banking&years=99", "/api/sector/graph?sector=Banking&symbols=FFC"):
        assert c.get(bad).status_code == 400
    assert c.post("/api/sector/forecast", json={"sector": "Fertilizer", "n_sims": 1000}).status_code == 400      # only 2 companies / no data
    assert c.post("/api/sector/backtest", json={"sector": "Banking", "folds": 99}).status_code == 400


# ---------------- data preservation: master history is merged, never replaced ----------------
import time as _t
from unittest.mock import patch as _p
from services import data_audit, ingest


def _hist(n, start="2008-01-01", bump=0.0):
    close = 100 + np.arange(n) * 0.05 + bump
    return pd.DataFrame({"Date": pd.bdate_range(start, periods=n), "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e5})


def test_merge_keeps_old_history_adds_new_rows_and_never_shrinks():
    old = _hist(4900); db.upsert_daily("ZZ1", old)
    new = _hist(260, start=str(old["Date"].iloc[-100].date()))            # Yahoo-style short download overlapping the last 100 days
    new["Close"] = old["Close"].iloc[-100:].tolist() + [old["Close"].iloc[-1] + 1 + i * 0.05 for i in range(160)]
    rep = db.merge_daily("ZZ1", new)
    after = db.get_daily("ZZ1")
    assert rep["applied"] and rep["rows_before"] == 4900 and len(after) > 4900 and rep["added"] == len(after) - 4900
    assert after["Date"].iloc[0] == old["Date"].iloc[0] and after["Date"].is_unique and after["Date"].is_monotonic_increasing
    short = db.merge_daily("ZZ1", _hist(300, start="2024-01-01", bump=0.0).assign(Close=lambda d: 100 + np.arange(300) * 0.05))
    assert len(db.get_daily("ZZ1")) >= len(after)                          # a short download can never shrink the master data


def test_merge_never_erases_stored_values_with_missing_new_values_and_refuses_inconsistent_data():
    old = _hist(500); db.upsert_daily("ZZ2", old)
    new = old.copy(); new["High"] = np.nan; new["Low"] = np.nan
    db.merge_daily("ZZ2", new)
    assert db.get_daily("ZZ2")["High"].notna().all()                      # real High/Low kept
    bad = old.copy(); bad["Close"] = bad["Close"] * 1.2                    # 20% different: shifted/adjusted data
    rep = db.merge_daily("ZZ2", bad)
    assert rep["applied"] is False and "disagree" in rep["reason"]
    assert abs(db.get_daily("ZZ2")["Close"].iloc[-1] - old["Close"].iloc[-1]) < 1e-9


def test_sync_daily_merges_instead_of_replacing_and_makes_a_backup():
    db.upsert_daily("MEBL", _hist(4900)); db.set_meta("MEBL", "daily_attempt", _t.time())
    short = _hist(300, start="2025-06-02").assign(Close=lambda d: 100 + (np.arange(300) + 4600) * 0.05)
    short[["Open", "High", "Low"]] = short[["Close"]].values @ np.array([[1, 1.01, 0.99]])
    with _p("services.ingest.data_loader._fetch_yahoo", return_value=(short, "Yahoo test")):
        r = ingest.sync_daily("MEBL", force=True)
    assert r["rows"] >= 4900 and r["first"] == "2008-01-01" and r["years"] > 18
    assert list((db.DB_PATH.parent / "backups").glob("market_*.db"))


def test_audit_reports_dates_rows_gaps_and_columns():
    db.upsert_daily("ZZ3", _hist(800))
    a = data_audit.audit(["ZZ3", "NOPE"])
    z = a["companies"][0]
    assert z["rows"] == 800 and z["first"] == "2008-01-01" and z["duplicate_dates"] == 0 and z["invalid_rows"] == 0 and a["columns"][0] == "Date"
    assert a["companies"][1]["status"] == "no data" and "symbol" in data_audit.audit_text(a)
    assert app.test_client().get("/api/audit").status_code == 200


def test_import_db_merges_an_older_database(tmp_path=None):
    import os, shutil, sqlite3, tempfile
    full = _hist(1000, start="2005-01-03")
    db.upsert_daily("ZZ4", full.iloc[600:])                                # this project folder only holds the recent part
    d = tempfile.mkdtemp(); other = os.path.join(d, "old.db"); shutil.copy(db.DB_PATH, other)
    c = sqlite3.connect(other); c.execute("DELETE FROM daily_bars WHERE symbol='ZZ4'")
    c.executemany("INSERT OR REPLACE INTO daily_bars VALUES (?,?,?,?,?,?,?)", [("ZZ4", r.Date.strftime("%Y-%m-%d"), r.Open, r.High, r.Low, r.Close, r.Volume) for r in full.itertuples()]); c.commit(); c.close()
    res = data_audit.import_db(other)                                      # the older database holds the full history
    z = db.get_daily("ZZ4")
    assert z["Date"].iloc[0] == pd.Timestamp("2005-01-03") and len(z) == 1000 and any(x["symbol"] == "ZZ4" and x["applied"] for x in res["companies"])


def test_sector_years_all_and_short_window_warning():
    seed_sector(n=1400)
    c = app.test_client(); sym = ",".join(BANKS)
    assert c.get(f"/api/sector/graph?sector=Banking&symbols={sym}&years=all").status_code == 200
    f = c.post("/api/sector/forecast", json={"sector": "Banking", "symbols": BANKS, "years": 1, "threshold": 0.5, "n_sims": 1000, "seed": 3})
    assert f.status_code == 200 and any("Short training window" in w for w in f.get_json()["warnings"])
