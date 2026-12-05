import io
import numpy as np
import pandas as pd
import pytest
from app import app
from services.data_cleaning import DataError, clean_dataframe
from services.stock_analysis import analyze


def make_df(n=60, **over):
    d = pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
                      "Open": 10.0, "High": 11.0, "Low": 9.0,
                      "Close": 10 + np.arange(n) * 0.1, "Volume": 1000})
    for k, v in over.items():
        d[k] = v
    return d


def test_cleaning_removes_duplicates_bad_rows_and_sorts():
    d = make_df(40)
    d = pd.concat([d.iloc[::-1], d.iloc[[0]]])                     # reversed + duplicate date
    d.loc[d.index[3], "Close"] = -5
    d.loc[d.index[4], "Date"] = "not-a-date"
    out, rep = clean_dataframe(d)
    assert out["Date"].is_monotonic_increasing and out["Date"].is_unique
    assert rep["duplicates"] >= 1 and rep["bad_prices"] == 1 and rep["bad_dates"] == 1


def test_missing_column_and_empty_and_too_short_rejected():
    with pytest.raises(DataError):
        clean_dataframe(make_df().drop(columns=["Volume"]))
    with pytest.raises(DataError):
        clean_dataframe(pd.DataFrame())
    with pytest.raises(DataError):
        clean_dataframe(make_df(5))


def test_analysis_values():
    df, _ = clean_dataframe(make_df(100, Close=100 * 1.001 ** np.arange(100)))
    s = analyze(df)
    assert s["avg_daily_return"] == pytest.approx(0.001, rel=1e-6)
    assert s["annualized_return"] == pytest.approx(0.252, rel=1e-6)
    assert s["annualized_volatility"] == pytest.approx(0.0, abs=1e-9)
    assert s["min_close"] < s["mean_close"] < s["max_close"]


def post(c, url, **kw):
    return c.post(url, json=kw)


def test_sample_dataset_and_simulation_endpoint_is_reproducible():
    c = app.test_client()
    d = c.get("/api/dataset?id=sample").get_json()
    assert d["info"]["is_sample"] and "SAMPLE DATA" in d["info"]["name"]
    a = post(c, "/api/simulate", dataset_id="sample", days=60, n_sims=1000, seed=11).get_json()
    b = post(c, "/api/simulate", dataset_id="sample", days=60, n_sims=1000, seed=11).get_json()
    assert a["result"]["summary"] == b["result"]["summary"]
    assert a["result"]["summary"]["percentiles"]["p5"] < a["result"]["summary"]["percentiles"]["p95"]
    assert 0 <= a["result"]["risk"]["prob_loss"] <= 1


def test_simulation_validation_errors():
    c = app.test_client()
    for bad in ({"n_sims": 7}, {"days": 0}, {"days": 99999}, {"sigma": -0.2}, {"s0": -1}, {"dataset_id": "nope"}):
        r = post(c, "/api/simulate", **{"dataset_id": "sample", **bad})
        assert r.status_code == 400 and "error" in r.get_json()


def test_csv_upload_valid_invalid_and_oversize():
    c = app.test_client()
    ok = make_df(80).to_csv(index=False).encode()
    r = c.post("/api/upload", data={"file": (io.BytesIO(ok), "x.csv")}, content_type="multipart/form-data")
    assert r.status_code == 200
    uid = r.get_json()["info"]["id"]
    assert post(c, "/api/simulate", dataset_id=uid, days=30, n_sims=100, seed=1).status_code == 200
    bad = c.post("/api/upload", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "x.csv")}, content_type="multipart/form-data")
    assert bad.status_code == 400
    txt = c.post("/api/upload", data={"file": (io.BytesIO(ok), "x.txt")}, content_type="multipart/form-data")
    assert txt.status_code == 400
    big = c.post("/api/upload", data={"file": (io.BytesIO(b"x" * (3 * 1024 * 1024)), "big.csv")},
                 content_type="multipart/form-data")
    assert big.status_code == 413
    assert "/home" not in str(bad.get_json())


def test_path_traversal_dataset_id_rejected():
    r = app.test_client().get("/api/dataset?id=upload:../../etc/passwd")
    assert r.status_code == 400


def test_pdf_download():
    r = post(app.test_client(), "/api/report", dataset_id="sample", days=60, n_sims=1000, seed=3)
    assert r.status_code == 200 and r.mimetype == "application/pdf" and r.data.startswith(b"%PDF")


def test_pages_render():
    c = app.test_client()
    assert c.get("/").status_code == 200 and c.get("/dashboard").status_code == 200


def test_analysis_window_and_sample_covers_five_years():
    c = app.test_client()
    d = c.get("/api/dataset?id=sample").get_json()
    assert d["info"]["years_covered"] >= 5
    full = d["stats"]["n_returns"]
    w1 = c.get("/api/dataset?id=sample&window=1").get_json()["stats"]
    assert w1["window_years"] == 1.0 and w1["n_returns"] < full / 3
    assert c.get("/api/dataset?id=sample&window=abc").get_json()["stats"]["window_years"] is None
    a = post(c, "/api/simulate", dataset_id="sample", days=30, n_sims=100, seed=2, window_years=3)
    assert a.status_code == 200


# ---------------- v6: database, timeframes, forecast anchor, backtest ----------------
import time as _time
from unittest.mock import patch as _patch
from models.gbm import simulate_gbm
from services import bars as B, db, ingest
from services.backtest import coverage_backtest


def _seed_daily(sym="MEBL", n=400):
    d = make_df(n, Close=100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0004, 0.012, n))))
    d["Date"] = pd.to_datetime(d["Date"])
    db.upsert_daily(sym, d)
    db.set_meta(sym, "daily_attempt", _time.time())
    db.set_meta(sym, "daily_sync", _time.time())
    db.set_meta(sym, "daily_source", "unit-test")
    return d


def test_db_roundtrip_and_psx_dataset_served_from_database():
    d = _seed_daily()
    got = db.get_daily("MEBL")
    assert len(got) == len(d) and got["Date"].is_monotonic_increasing
    r = app.test_client().get("/api/dataset?id=psx:MEBL")
    assert r.status_code == 200 and "Local database" in r.get_json()["info"]["source"]


def test_empty_psx_history_gives_clear_error_not_crash():
    db.set_meta("FFC", "daily_attempt", _time.time())
    r = app.test_client().get("/api/dataset?id=psx:FFC")
    assert r.status_code == 400 and "FFC" in r.get_json()["error"]


def test_ticks_to_bars_ohlc_volume_and_alignment():
    base = int(pd.Timestamp("2026-11-24 09:30:00").timestamp()) - 5 * 3600          # 09:30 PKT as epoch UTC
    rows = [(base + 5, 100.0, 10.0), (base + 20, 103.0, 5.0), (base + 50, 99.0, 1.0), (base + 70, 101.0, 4.0)]
    db.insert_ticks("LUCK", rows)
    t = db.get_ticks("LUCK")
    b1 = B.ticks_to_bars(t, "1m")
    assert len(b1) == 2 and b1.iloc[0]["Open"] == 100 and b1.iloc[0]["High"] == 103 and b1.iloc[0]["Low"] == 99
    assert b1.iloc[0]["Close"] == 99 and b1.iloc[0]["Volume"] == 16
    assert str(b1.index[0]) == "2026-11-24 09:30:00"
    h = B.ticks_to_bars(t, "1h")
    assert len(h) == 1 and str(h.index[0]) == "2026-11-24 09:30:00" and h.iloc[0]["Volume"] == 20
    assert db.insert_ticks("LUCK", rows) == 0                                         # duplicates ignored


def test_weekly_monthly_bars_and_future_times_skip_weekends_and_nights():
    d = make_df(300); d["Date"] = pd.to_datetime(d["Date"])
    d["High"], d["Low"] = d["Close"] * 1.01, d["Close"] * 0.99
    w = B.daily_to_bars(d, "1W")
    assert len(w) < 70 and w["High"].max() >= w["Close"].max()
    ft = B.future_times("2026-11-27 15:29:00", "1m", 3)               # Friday just before close
    assert ft[1].startswith("2026-11-30 09:30") and ft[2].startswith("2026-11-30 09:31")
    fd = B.future_times("2026-11-27", "1D", 2)                        # Friday -> Monday, Tuesday
    assert fd == ["2026-11-27", "2026-11-30", "2026-12-01"]
    assert B.dt_years("1m") == pytest.approx(1 / (252 * 360)) and B.dt_years("1D") == pytest.approx(1 / 252)


def test_bars_api_daily_intraday_and_errors():
    _seed_daily()
    c = app.test_client()
    d = c.get("/api/bars?id=psx:MEBL&tf=1D&limit=50").get_json()
    assert len(d["times"]) == 50 and d["tf"] == "1D"
    assert c.get("/api/bars?id=sample&tf=1W").status_code == 200
    assert c.get("/api/bars?id=upload:x&tf=5m").status_code == 400             # intraday needs a PSX stock or the SAMPLE data
    assert c.get("/api/bars?id=sample&tf=7d").status_code == 400
    with _patch("app.data_loader.fetch_yahoo_intraday", side_effect=DataError("offline")):
        r = c.get("/api/bars?id=psx:OGDC&tf=5m").get_json()                    # no ticks, no yahoo -> note, not crash
    assert r["times"] == [] and "No 5m bars" in r["note"]


def test_forecast_anchor_times_and_intraday_horizon():
    _seed_daily()
    c = app.test_client()
    a = post(c, "/api/simulate", dataset_id="psx:MEBL", tf="1D", steps=10, n_sims=1000, seed=4).get_json()
    t = a["result"]["times"]
    assert len(t) == 11 and a["result"]["bands"]["p50"][0] == pytest.approx(a["params"]["s0"])
    assert a["result"]["tf"] == "1D" and all(pd.Timestamp(x).weekday() < 5 for x in t)
    base = int(pd.Timestamp("2026-11-24 10:00:00").timestamp()) - 5 * 3600
    db.insert_ticks("MEBL", [(base + i * 30, 100 + (i % 7) * 0.1, 1.0) for i in range(40)])
    b = post(c, "/api/simulate", dataset_id="psx:MEBL", tf="5m", steps=12, n_sims=1000, seed=4).get_json()
    assert b["params"]["tf"] == "5m" and len(b["result"]["times"]) == 13
    assert post(c, "/api/simulate", dataset_id="upload:x", tf="5m", steps=5, n_sims=100).status_code == 400
    assert post(c, "/api/simulate", dataset_id="psx:MEBL", tf="1M", steps=61, n_sims=100).status_code == 400


def test_shorter_timeframe_gives_narrower_range_for_same_volatility():
    from models.monte_carlo import run_monte_carlo, summarize_final_prices
    w = lambda tf: (lambda s: s["percentiles"]["p95"] - s["percentiles"]["p5"])(summarize_final_prices(
        run_monte_carlo(100, 0.1, 0.3, 10, 5000, seed=1, dt=B.dt_years(tf))))
    assert w("1m") < w("1h") < w("1D")


def test_backtest_calibration_on_true_gbm_and_input_checks():
    p = simulate_gbm(100, 0.08, 0.25, 3000, 1, seed=11)[0]
    dates = pd.bdate_range("2010-01-01", periods=len(p)).strftime("%Y-%m-%d").values
    r = coverage_backtest(p, dates, horizon=21, window=504, step=5)
    assert 0.82 <= r["coverage_90"] <= 0.97 and 0.35 <= r["coverage_50"] <= 0.65 and r["n_tests"] > 300
    assert abs(r["calibration"][0]["empirical"] - 0.05) < 0.06
    with pytest.raises(ValueError):
        coverage_backtest(p[:100], dates[:100], 21, 504, 5)


def test_backtest_endpoint():
    c = app.test_client()
    r = c.get("/api/backtest?id=sample&horizon=21&window_years=2&step=10")
    assert r.status_code == 200 and 0 <= r.get_json()["coverage_90"] <= 1
    assert c.get("/api/backtest?id=sample&horizon=21&window_years=50").status_code == 400


def test_collect_once_stores_tick_with_volume_delta():
    st = [{"ticker": "PPL", "name": "x", "psx": "PPL", "yahoo": "PPL.KA"}]
    q = lambda v, t: {"price": 100.0 + v / 1000, "as_of_epoch": t, "as_of_date": "2026-11-24", "volume": v}
    t0 = 1_800_000_000
    with _patch("services.ingest.live_quote.get_live_quote", side_effect=[q(1000, t0), q(1600, t0 + 60)]):
        assert ingest.collect_once(st) == 1 and ingest.collect_once(st) == 1
    t = db.get_ticks("PPL")
    assert len(t) == 2 and pd.isna(t["volume"].iloc[0]) and t["volume"].iloc[1] == 600


def test_status_and_cors_and_frontend_files():
    c = app.test_client()
    s = c.get("/api/status").get_json()
    assert any(x["symbol"] == "MEBL" and x["daily_rows"] > 0 for x in s["symbols"])
    r = c.get("/api/stocks")
    assert r.headers["Access-Control-Allow-Origin"] == "*" and "5m" in r.get_json()["timeframes"]
    assert c.get("/js/app.js").status_code == 200 and c.get("/css/app.css").status_code == 200
    assert c.get("/../app.py").status_code == 404 and c.get("/nope.js").status_code == 404


# ---------------- v7: multi-node PSX client, Yahoo fixes, OHLC enrichment ----------------
import sys as _sys
import types as _types
from services import psx_http


class _Resp:
    def __init__(self, code, text="", data=None, headers=None):
        self.status_code, self.text, self._d, self.headers = code, text, data, headers or {}

    def json(self):
        return self._d


def test_psx_http_skips_nodes_that_404_data_routes_and_pins_the_good_one():
    psx_http.MIN_INTERVAL = 0
    psx_http._state.update({"pinned": None, "cooldown": {"data": 0.0, "page": 0.0}})
    calls = []

    def fake_send(method, ip, path, data=None, timeout=15):
        calls.append(ip)
        return _Resp(404) if ip == "1.1.1.1" else _Resp(200, data={"data": [[1, 2]]})
    with _patch("services.psx_http.candidates", return_value=["1.1.1.1", "2.2.2.2"]), _patch("services.psx_http._send", side_effect=fake_send):
        r = psx_http.get("/timeseries/eod/MEBL")
        assert r.json()["data"] == [[1, 2]] and calls == ["1.1.1.1", "2.2.2.2"] and psx_http._state["pinned"] == "2.2.2.2"
    with _patch("services.psx_http._send", return_value=_Resp(404)), _patch("services.psx_http.candidates", return_value=["1.1.1.1"]):
        psx_http._state["pinned"] = None
        with pytest.raises(DataError):
            psx_http.get("/x")


def test_psx_http_stands_down_on_429():
    psx_http.MIN_INTERVAL = 0
    psx_http._state.update({"pinned": None, "cooldown": {"data": 0.0, "page": 0.0}})
    with _patch("services.psx_http.candidates", return_value=["1.1.1.1"]), _patch("services.psx_http._send", return_value=_Resp(429, headers={"Retry-After": "120"})):
        with pytest.raises(DataError):
            psx_http.get("/x")
    with pytest.raises(DataError):
        psx_http.get("/y")                                   # still cooling down, no request is made
    psx_http._state["cooldown"] = {"data": 0.0, "page": 0.0}


def test_yahoo_period_fallback_and_no_one_day_date_shift():
    idx = pd.date_range("2024-01-01", periods=40, freq="B", tz="Asia/Karachi")
    good = pd.DataFrame({"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 1000.0}, index=idx)
    good.index.name = "Date"
    periods = []

    class T:
        def __init__(self, s): pass

        def history(self, period, auto_adjust=False):
            periods.append(period)
            return pd.DataFrame() if period in ("max", "20y") else good
    fake = _types.ModuleType("yfinance"); fake.Ticker = T
    old = _sys.modules.get("yfinance"); _sys.modules["yfinance"] = fake
    try:
        from services.data_loader import _fetch_yahoo
        df, src = _fetch_yahoo("MEBL.KA")
    finally:
        _sys.modules["yfinance"] = old if old else _sys.modules.pop("yfinance")
    assert periods == ["max", "20y", "15y"] and "15y" in src
    clean, _ = clean_dataframe(df, require_all_columns=False)
    assert clean["Date"].iloc[0] == pd.Timestamp("2024-01-01") and clean["Date"].iloc[-1] == idx[-1].tz_localize(None).normalize()


def test_replace_daily_removes_old_rows_and_cleaning_fill_rules():
    d = make_df(60); d["Date"] = pd.to_datetime(d["Date"])
    db.upsert_daily("HBL", d)
    shifted = d.copy(); shifted["Date"] = shifted["Date"] - pd.Timedelta(days=1)
    db.replace_daily("HBL", shifted)
    assert len(db.get_daily("HBL")) == 60
    x = make_df(40); x.loc[5, ["High", "Low"]] = np.nan; x["Open"] = x["Close"] - 0.5
    c, rep = clean_dataframe(x, require_all_columns=False)
    assert c.loc[5, "High"] == pytest.approx(c.loc[5, "Close"]) and c.loc[5, "Low"] == pytest.approx(c.loc[5, "Close"] - 0.5)
    y = make_df(40); y["High"] = np.nan; y["Low"] = np.nan
    c2, _ = clean_dataframe(y, require_all_columns=False)
    assert c2["High"].isna().all()                              # unknown stays unknown, never invented


def test_psx_historical_html_table_parsing_and_sync_enrichment():
    html = ("<table><thead><tr><th>DATE</th><th>OPEN</th><th>HIGH</th><th>LOW</th><th>CLOSE</th><th>VOLUME</th></tr></thead>"
            "<tbody><tr><td>Nov 27, 2026</td><td>551.00</td><td>556.50</td><td>547.10</td><td>548.74</td><td>1,234,567</td></tr>"
            "<tr><td>Nov 26, 2026</td><td>550.00</td><td>553.00</td><td>549.00</td><td>551.67</td><td>900,100</td></tr></tbody></table>")
    with _patch("services.psx_http.post", return_value=_Resp(200, text=html)):
        from services.data_loader import _fetch_psx_historical
        df, src = _fetch_psx_historical("MEBL", months=1)
    assert len(df) == 2 and df["Volume"].iloc[0] == 1234567 and df["High"].iloc[0] == 556.5 and "historical" in src
    # sync: Yahoo fails, EOD feed has no High/Low, recent months are enriched from the historical tables
    n = 1400
    dates = pd.bdate_range(end="2026-11-27", periods=n)
    close = 100 + np.arange(n) * 0.1
    eod = pd.DataFrame({"Date": dates, "Open": close - 0.2, "High": np.nan, "Low": np.nan, "Close": close, "Volume": 1000.0})
    hist = pd.DataFrame({"Date": dates[-300:], "Open": close[-300:] - 0.2, "High": close[-300:] + 1, "Low": close[-300:] - 1,
                         "Close": close[-300:], "Volume": 1000.0})
    with _patch("services.ingest.data_loader._fetch_yahoo", side_effect=DataError("no")), \
         _patch("services.ingest.data_loader._fetch_psx_portal", return_value=(eod, "PSX eod")), \
         _patch("services.ingest.data_loader._fetch_psx_historical", return_value=(hist, "PSX historical tables")):
        r = ingest.sync_daily("LUCK", force=True)
    assert r["years"] >= 5 and "recent OHLC" in r["source"]
    b = app.test_client().get("/api/bars?id=psx:LUCK&tf=1D&limit=200").get_json()
    assert b["has_ohlc"] is True and b["high"][-1] > b["close"][-1]


def test_original_seven_companies_are_preserved_and_new_ones_added():
    from services import data_loader
    st = {x["ticker"]: x for x in data_loader.list_stocks()}
    for t, name in (("MEBL", "Meezan Bank"), ("FFC", "Fauji Fertilizer Company"), ("LUCK", "Lucky Cement"), ("OGDC", "Oil and Gas Development Company"),
                    ("HBL", "Habib Bank"), ("UBL", "United Bank"), ("PPL", "Pakistan Petroleum")):
        assert t in st and st[t]["name"] == name and st[t]["yahoo"] == t + ".KA"
    assert len(st) >= 20 and all(x.get("sector") for x in st.values()) and "ENGRO" not in st


def test_psx_http_503_on_data_routes_does_not_block_company_page():
    psx_http.MIN_INTERVAL = 0
    psx_http._state.update({"pinned": None, "cooldown": {"data": 0.0, "page": 0.0}})

    def fake_send(method, ip, path, data=None, timeout=15):
        return _Resp(503) if path.startswith("/timeseries") else _Resp(200, text="<html>ok</html>")
    with _patch("services.psx_http.candidates", return_value=["1.1.1.1", "2.2.2.2"]), _patch("services.psx_http._send", side_effect=fake_send):
        with pytest.raises(DataError):
            psx_http.get("/timeseries/eod/MEBL")
        try:
            psx_http.get("/timeseries/int/MEBL")                          # data class cooling down: fails fast
            raise AssertionError("expected DataError")
        except DataError as ex:
            assert "not retrying" in str(ex)
        assert psx_http.get("/company/MEBL").text == "<html>ok</html>"       # page class unaffected
    psx_http._state["cooldown"] = {"data": 0.0, "page": 0.0}


# ---------------- v9: sample intraday, empty state, sparkline, 52-week range ----------------
from services.live_quote import next_open
from services.sample_intraday import sample_ticks


def test_sample_intraday_is_valid_labelled_and_matches_daily_bounds():
    df, _ = data_loader_load_sample()
    t = sample_ticks(df, sessions=5)
    assert len(t) == 5 * 721 and t["price"].min() >= df.tail(5)["Low"].min() - 1e-9 and t["price"].max() <= df.tail(5)["High"].max() + 1e-9
    day = B.ticks_to_bars(t, "1m")
    assert day.index.min().hour == 9 and day.index.min().minute == 30 and day.index.max().hour <= 15
    last = df.iloc[-1]
    d5 = B.ticks_to_bars(t, "4h")
    assert d5["Volume"].tail(2).sum() == pytest.approx(float(last["Volume"]), rel=1e-6)
    c = app.test_client()
    r = c.get("/api/bars?id=sample&tf=15m&limit=100").get_json()
    assert len(r["times"]) == 100 and "SAMPLE DATA" in r["source"] and r["has_ohlc"] is True
    f = post(c, "/api/simulate", dataset_id="sample", tf="5m", steps=12, n_sims=1000, seed=3).get_json()
    assert f["params"]["tf"] == "5m" and len(f["result"]["times"]) == 13 and "intraday" in f["result"]["note"]


def data_loader_load_sample():
    from services import data_loader
    return data_loader.load_dataset("sample")


def test_empty_state_when_no_ticks_and_yahoo_fails_with_any_exception():
    with _patch("app.data_loader.fetch_yahoo_intraday", side_effect=RuntimeError("boom")):
        r = app.test_client().get("/api/bars?id=psx:UBL&tf=1m").get_json()
    assert r["empty_state"] is True and r["times"] == [] and "next session opens" in r["note"] and r["ticks"] == 0


def test_next_open_skips_weekends_and_closed_hours():
    from datetime import datetime
    assert next_open(datetime(2026, 11, 28, 11, 0, tzinfo=PKT_TZ)) == "Mon 2026-11-30 09:30 PKT"      # Saturday
    assert next_open(datetime(2026, 11, 25, 8, 0, tzinfo=PKT_TZ)) == "Wed 2026-11-25 09:30 PKT"       # before open
    assert next_open(datetime(2026, 11, 27, 16, 0, tzinfo=PKT_TZ)) == "Mon 2026-11-30 09:30 PKT"      # Friday after close


from services.live_quote import PKT as PKT_TZ


def test_sparkline_and_52_week_range():
    _seed_daily("HBL", 400)
    fake = {"price": 110.0, "ldcp": 100.0, "market": "closed", "as_of": "x"}
    with _patch("app.get_live_quote", return_value=fake):
        items = app.test_client().get("/api/watchlist").get_json()["items"]
    hbl = [i for i in items if i["ticker"] == "HBL"][0]
    assert len(hbl["spark"]) == 40 and all(isinstance(v, float) for v in hbl["spark"])
    d = app.test_client().get("/api/dataset?id=sample").get_json()["info"]["range_52w"]
    assert d["low"] < d["high"]
