"""Stock Price Scenario Simulator - backend API (Flask) + static frontend host.

Frontend: frontend/ (plain HTML/CSS/JS, talks to /api/* only; can be hosted separately, see frontend/js/config.js).
Backend:  this file + models/ (maths) + services/ (data, database, live quotes, PDF).
Run:      python app.py
"""
import io
import os
import secrets
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from models.monte_carlo import (ALLOWED_SIM_COUNTS, histogram, percentile_bands, run_monte_carlo, scenarios,
                                summarize_final_prices)
from models.risk_analysis import risk_report
from services import bars as B
from services import data_loader, db, features as feat, sectors
from gnn import backtest as gnn_backtest, forecast as gnn_forecast
from gnn.graph import corr_matrix, graph_payload
from services.backtest import coverage_backtest
from services.data_cleaning import DataError
from services.live_quote import PKT, get_live_quote, market_status, next_open
from services.sample_intraday import LABEL as SAMPLE_INTRADAY_LABEL, sample_ticks
from services.report_generator import build_pdf
from services.stock_analysis import analyze, daily_returns_series, estimate_params

BASE = Path(__file__).resolve().parent
FRONTEND = BASE / "frontend"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024          # 2 MB upload cap


def err(msg, code=400):
    return jsonify({"error": msg}), code


@app.after_request
def cors(resp):
    """Read-only API: allow a separately hosted frontend (see frontend/js/config.js)."""
    if request.path.startswith(("/api/", "/vendor/")):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.errorhandler(413)
def too_large(_):
    return err("File too large. Maximum upload size is 2 MB.", 413)


@app.errorhandler(DataError)
def data_error(e):
    return err(str(e))


# ---------- frontend hosting ----------
@app.route("/")
@app.route("/dashboard")
def index():
    return send_from_directory(FRONTEND, "index.html")


@app.route("/gnn")
def gnn_lab():
    return send_from_directory(FRONTEND, "gnn.html")


@app.route("/lstm")
def lstm_lab():
    return send_from_directory(FRONTEND, "lstm.html")


@app.route("/about")
def about():
    return send_from_directory(FRONTEND, "about.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    if filename.startswith("api/") or not (FRONTEND / filename).is_file():
        abort(404)
    return send_from_directory(FRONTEND, filename)


def _plotly_dir():
    try:
        import plotly
        return Path(plotly.__file__).parent / "package_data"
    except ImportError:
        return None


@app.route("/vendor/plotly.min.js")
def plotly_js():
    d = _plotly_dir()
    if d and (d / "plotly.min.js").exists():
        return send_from_directory(d, "plotly.min.js", mimetype="text/javascript")
    return ("document.write('<script src=\"https://cdn.plot.ly/plotly-2.35.2.min.js\"><\\/script>')",
            200, {"Content-Type": "text/javascript"})


# ---------- helpers ----------
def _years(v):
    try:
        y = float(v)
        return y if 0 < y <= 50 else None
    except (TypeError, ValueError):
        return None


def _num(body, key, default=None):
    v = body.get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        raise DataError(f"'{key}' must be a number.")


def _stock(ds):
    if not ds.startswith("psx:"):
        raise DataError("This needs a PSX stock.")
    t = ds.split(":", 1)[1]
    st = next((x for x in data_loader.list_stocks() if x["ticker"] == t), None)
    if st is None:
        raise DataError("Unknown ticker.")
    return st


def dataset_payload(df, info, years=None):
    stats = analyze(df, years)
    ret = daily_returns_series(df)
    has_ohlc = bool(((df["High"] - df["Low"]).abs() > 0).mean() > 0.5)
    clean = lambda col: df[col].round(4).where(df[col].notna(), None).tolist()
    info = {**info, "first_date": df["Date"].iloc[0].strftime("%Y-%m-%d"),
            "last_date": df["Date"].iloc[-1].strftime("%Y-%m-%d"), "n_rows": int(len(df)),
            "last_close": float(df["Close"].iloc[-1]),
            "years_covered": round((df["Date"].iloc[-1] - df["Date"].iloc[0]).days / 365.25, 2)}
    t52 = df.tail(252)
    hi = t52["High"].max() if t52["High"].notna().any() else t52["Close"].max()
    lo = t52["Low"].min() if t52["Low"].notna().any() else t52["Close"].min()
    info["range_52w"] = {"low": float(lo), "high": float(hi)}
    table = df.tail(100).iloc[::-1].copy()
    table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
    return {"info": info, "stats": stats,
            "series": {"dates": df["Date"].dt.strftime("%Y-%m-%d").tolist(), "close": df["Close"].round(4).tolist(),
                       "open": clean("Open"), "high": clean("High"), "low": clean("Low"), "volume": clean("Volume"),
                       "has_ohlc": has_ohlc,
                       "ret_dates": ret["Date"].dt.strftime("%Y-%m-%d").tolist(),
                       "returns": (ret["Return"] * 100).round(4).tolist()},
            "table": table.replace({np.nan: None}).to_dict("records")}


# ---------- data API ----------
@app.get("/api/stocks")
def api_stocks():
    return jsonify({"stocks": data_loader.list_stocks(), "timeframes": B.ALL_TFS, "default_steps": B.DEFAULT_STEPS,
                    "max_steps": B.MAX_STEPS, "sim_counts": list(ALLOWED_SIM_COUNTS)})


@app.get("/api/status")
def api_status():
    now = datetime.now(PKT)
    return jsonify({"market": market_status(), "now_pkt": now.strftime("%Y-%m-%d %H:%M:%S"), "next_open": next_open(),
                    "symbols": db.status([s["ticker"] for s in data_loader.list_stocks()])})


@app.post("/api/sync")
def api_sync():
    from services import ingest
    t = str((request.get_json(silent=True) or {}).get("symbol", "")).upper()
    data_loader._find_stock(t)
    return jsonify(ingest.sync_daily(t, force=True))


@app.get("/api/dataset")
def api_dataset():
    ds = request.args.get("id", "sample")
    df, info = data_loader.load_dataset(ds, refresh=request.args.get("refresh") == "1")
    return jsonify(dataset_payload(df, info, _years(request.args.get("window"))))


@app.get("/api/bars")
def api_bars():
    ds, tf = request.args.get("id", "sample"), request.args.get("tf", "1D")
    try:
        limit = max(0, min(int(request.args.get("limit", 400)), 6000))
    except ValueError:
        limit = 400
    if tf not in B.ALL_TFS:
        return err("Unknown time frame.")
    if tf in B.DAILY:
        df, info = data_loader.load_dataset(ds)
        b = B.daily_to_bars(df, tf)
        shown = b.iloc[-limit:] if limit else b
        out = B.bars_payload(b, tf, limit)
        out["has_ohlc"] = bool(shown["High"].notna().any() and ((shown["High"] - shown["Low"]).abs() > 0).mean() > 0.5)
        out.update({"source": info["source"], "note": None})
        return jsonify(out)
    if ds == "sample":
        df, _ = data_loader.load_dataset("sample")
        out = B.bars_payload(B.ticks_to_bars(sample_ticks(df), tf), tf, limit)
        out.update({"has_ohlc": True, "source": SAMPLE_INTRADAY_LABEL, "note": None, "empty_state": False})
        return jsonify(out)
    st = _stock(ds)
    sym = st["ticker"]
    nticks = len(db.get_ticks(sym))
    bars = B.ticks_to_bars(db.get_ticks(sym), tf)
    source, note, empty = "Local tick database (live quotes recorded by the collector)", None, False
    if len(bars) < 20:
        try:
            bars, source = data_loader.fetch_yahoo_intraday(st["yahoo"], tf), "Yahoo Finance intraday (delayed)"
        except Exception:                                   # Yahoo has no intraday data for most PSX symbols
            empty = len(bars) == 0
            note = (f"No {tf} bars for {sym} yet. The free PSX intraday feeds are not available, so intraday bars are built from "
                    f"live quotes recorded while the market is open (ticks stored so far: {nticks}). Market is {market_status()}; "
                    f"next session opens {next_open()}. Keep python app.py running during market hours, or preview the "
                    "intraday features now with SAMPLE DATA.")
    out = B.bars_payload(bars, tf, limit)
    out.update({"has_ohlc": True, "source": source, "note": note, "empty_state": empty,
                "market": market_status(), "next_open": next_open(), "ticks": nticks})
    return jsonify(out)


def _quote_row(st):
    base = {"ticker": st["ticker"], "name": st["name"]}
    try:
        q = get_live_quote(st["ticker"], st)
    except Exception as e:
        return {**base, "error": str(e)[:140]}
    ref = q.get("ldcp")
    try:
        spark = db.recent_closes(st["ticker"], 40)
    except Exception:
        spark = []
    return {**base, "spark": spark, "price": q["price"], "market": q["market"], "as_of": q.get("as_of"), "source": q.get("source"),
            "open": q.get("open"), "day_high": q.get("day_high"), "day_low": q.get("day_low"),
            "volume": q.get("volume"), "ldcp": ref,
            "change": (q["price"] - ref) if ref else None,
            "change_pct": (q["price"] / ref - 1) * 100 if ref else None}


@app.get("/api/watchlist")
@app.get("/api/market")
def api_watchlist():
    """Market-watch rows for every listed stock (fetched in parallel, cached 30 s per ticker)."""
    from concurrent.futures import ThreadPoolExecutor
    stocks = data_loader.list_stocks()
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(stocks)))) as ex:
        items = list(ex.map(_quote_row, stocks))
    return jsonify({"items": items, "market": market_status()})


@app.get("/api/quote")
def api_quote():
    ds = request.args.get("id", "")
    if not ds.startswith("psx:"):
        return err("Live quotes are only available for PSX stocks, not sample or uploaded data.")
    st = _stock(ds)
    q = dict(get_live_quote(st["ticker"], st))
    if q.get("ldcp"):
        q.update({"prev_close": q["ldcp"], "change": q["price"] - q["ldcp"],
                  "change_pct": (q["price"] / q["ldcp"] - 1) * 100})
        return jsonify(q)
    try:
        df, _ = data_loader.load_dataset(ds)
        closes = df["Close"]
        same_day = df["Date"].iloc[-1].strftime("%Y-%m-%d") == q["as_of_date"]
        ref = float(closes.iloc[-2] if same_day and len(closes) > 1 else closes.iloc[-1])
        q.update({"prev_close": ref, "change": q["price"] - ref, "change_pct": (q["price"] / ref - 1) * 100})
    except Exception:
        q.update({"prev_close": None, "change": None, "change_pct": None})
    return jsonify(q)


@app.post("/api/upload")
def api_upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return err("No file received.")
    if not f.filename.lower().endswith(".csv"):
        return err("Only .csv files are accepted.")
    uid, df, rep = data_loader.save_upload(f.read())
    df2, info = data_loader.load_upload(uid)
    return jsonify(dataset_payload(df2, info))


# ---------- forecast (Monte Carlo on GBM) ----------
def run_simulation(body):
    ds_id = str(body.get("dataset_id", "sample"))
    tf = str(body.get("tf", "1D"))
    if tf not in B.ALL_TFS:
        raise DataError("Unknown time frame.")
    df, info = data_loader.load_dataset(ds_id)
    years = _years(body.get("window_years"))
    stats = analyze(df, years)
    ticks = None
    if B.is_intraday(tf):
        if ds_id == "sample":
            ticks = sample_ticks(df)
        elif ds_id.startswith("psx:"):
            ticks = db.get_ticks(_stock(ds_id)["ticker"])
        else:
            raise DataError("Intraday forecasts need a PSX stock with recorded ticks (or the SAMPLE data).")
    est_mu, est_sigma, note = estimate_params(stats, tf, ticks)
    s0 = _num(body, "s0", stats["last_close"])
    mu, sigma = _num(body, "mu", est_mu), _num(body, "sigma", est_sigma)
    try:
        steps, n_sims = int(body.get("steps", body.get("days", B.DEFAULT_STEPS[tf]))), int(body.get("n_sims", 1000))
    except (TypeError, ValueError):
        raise DataError("Steps and simulations must be whole numbers.")
    seed = body.get("seed")
    seed = None if seed in (None, "") else int(seed)
    if seed is None:
        seed = secrets.randbelow(2 ** 31)
    try:
        paths = run_monte_carlo(s0, mu, sigma, steps, n_sims, seed, dt=B.dt_years(tf), max_steps=B.MAX_STEPS[tf])
    except ValueError as e:
        raise DataError(str(e))
    # anchor of the forecast on the time axis = time of the last bar of this time frame
    if B.is_intraday(tf):
        tb = B.ticks_to_bars(ticks, tf)
        anchor = tb.index[-1] if len(tb) else pd.Timestamp.now(tz=PKT).tz_localize(None).floor("min")
    else:
        anchor = B.daily_to_bars(df, tf).index[-1]
    summary = summarize_final_prices(paths)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_sims, size=min(40, n_sims), replace=False)
    result = {"summary": summary, "bands": percentile_bands(paths), "histogram": histogram(paths[:, -1]),
              "sample_paths": paths[idx].round(4).tolist(), "scenarios": scenarios(s0, summary),
              "risk": risk_report(paths[:, -1], s0), "times": B.future_times(anchor, tf, steps), "tf": tf,
              "note": note}
    params = {"s0": s0, "mu": mu, "sigma": sigma, "days": steps, "steps": steps, "tf": tf, "n_sims": n_sims,
              "seed": seed}
    return dataset_payload(df, info, years), params, result, stats, df


@app.post("/api/simulate")
def api_simulate():
    body = request.get_json(silent=True) or {}
    _, params, result, stats, _ = run_simulation(body)
    return jsonify({"params": params, "result": result, "historical": {
        "annualized_volatility": stats["annualized_volatility"], "annualized_return": stats["annualized_return"]}})


@app.get("/api/backtest")
def api_backtest():
    ds = request.args.get("id", "sample")
    df, _ = data_loader.load_dataset(ds)
    try:
        horizon = int(request.args.get("horizon", 21))
        window = int(round(float(request.args.get("window_years", 3)) * 252))
        step = int(request.args.get("step", 5))
        out = coverage_backtest(df["Close"].values, df["Date"].dt.strftime("%Y-%m-%d").values, horizon, window, step)
    except ValueError as e:
        raise DataError(str(e))
    return jsonify(out)


@app.post("/api/report")
def api_report():
    body = request.get_json(silent=True) or {}
    ds, params, result, stats, df = run_simulation(body)
    pdf = build_pdf({"info": ds["info"], "stats": stats, "params": params, "result": result,
                     "history_close": df["Close"].tolist()})
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name="stock_scenario_report.pdf")


# ---------- sector analysis: correlation graph, GNN forecast, model comparison ----------
_SECTOR_CACHE = {}


def _cached(kind, key, fn):
    """Small in-memory cache so repeated clicks do not retrain; the key includes the last stored date of every company."""
    stamp = tuple((r["symbol"], r["last"], r["daily_rows"]) for r in db.status(list(key[1])))
    k = (kind, key, stamp)
    if k not in _SECTOR_CACHE:
        if len(_SECTOR_CACHE) >= 12:
            _SECTOR_CACHE.pop(next(iter(_SECTOR_CACHE)))
        _SECTOR_CACHE[k] = fn()
    return _SECTOR_CACHE[k]


def _sector_args(src):
    """Validated sector request parameters (works for query strings and JSON bodies)."""
    get = src.get
    sector = str(get("sector", "Banking"))
    sym = get("symbols") or None
    if isinstance(sym, str):
        sym = [x.strip() for x in sym.split(",") if x.strip()]
    members = sectors.members(sector, sym)
    syms = [m["ticker"] for m in members]
    try:
        yv = get("years", 5)
        years = 30.0 if str(yv).lower() in ("all", "0", "max") else float(yv)             # 'All' = every stored year (up to 30)
        thr = float(get("threshold", 0.6))
        seed = int(get("seed", 42) or 42)
    except (TypeError, ValueError):
        raise DataError("years, threshold and seed must be numbers.")
    if not 0.5 <= years <= 30:
        raise DataError("Historical period must be between 0.5 and 30 years (or 'all').")
    if not 0.1 <= thr <= 0.95:
        raise DataError("Correlation threshold must be between 0.10 and 0.95.")
    return sector, syms, years, thr, seed


def _fnum(v):
    return None if v is None or (isinstance(v, float) and v != v) else float(v)


@app.get("/api/audit")
def api_audit():
    """Read-only audit of the stored master dataset (dates, rows, gaps, duplicates, columns)."""
    from services import data_audit
    return jsonify(data_audit.audit())


@app.get("/api/sectors")
def api_sectors():
    return jsonify({"max_companies": sectors.MAX_GNN_COMPANIES, "sectors": [
        {"name": k, "count": len(v), "gnn_ready": len(v) >= 3, "companies": [{"ticker": x["ticker"], "name": x["name"]} for x in v]}
        for k, v in sorted(sectors.sector_map().items())]})


@app.get("/api/sector/overview")
def api_sector_overview():
    sector, syms, years, _, _ = _sector_args(request.args)
    dfs, reports = feat.load_many(syms, years)
    rows, series = [], {}
    for r in reports:
        row = dict(r)
        if r["status"] == "ok":
            d = dfs[r["symbol"]]; last, prev = d.iloc[-1], d["Close"].iloc[-2]
            row.update({"close": float(last["Close"]), "open": _fnum(last["Open"]), "high": _fnum(last["High"]), "low": _fnum(last["Low"]),
                        "volume": _fnum(last["Volume"]), "change_pct": float((last["Close"] / prev - 1) * 100), "volatility": _fnum(last["Volatility"] * 100)})
            w = d.set_index("Date")["Close"].resample("W-FRI").last().dropna()
            series[r["symbol"]] = {"dates": [x.strftime("%Y-%m-%d") for x in w.index], "rebased": [round(float(v), 3) for v in (w / w.iloc[0] * 100)]}
        rows.append(row)
    return jsonify({"sector": sector, "years": years, "max_companies": sectors.MAX_GNN_COMPANIES, "companies": rows, "series": series,
                    "warnings": [f"{r['symbol']}: {r['message']}" for r in reports if r["status"] != "ok"],
                    "disclaimer": gnn_forecast.DISCLAIMER})


@app.get("/api/sector/graph")
def api_sector_graph():
    sector, syms, years, thr, _ = _sector_args(request.args)
    dfs, reports = feat.load_many(syms, years)
    if len(dfs) < 2:
        raise DataError("At least 2 companies with stored history are needed to build a graph.")
    import pandas as pd
    rets = pd.concat({s: d.set_index("Date")["LogReturn"] for s, d in dfs.items()}, axis=1).dropna()
    g = graph_payload(corr_matrix(rets.values), list(dfs), thr, {r["symbol"]: r["name"] for r in reports})
    g.update({"sector": sector, "days_used": int(len(rets)), "warnings": [f"{r['symbol']}: {r['message']}" for r in reports if r["status"] != "ok"]})
    return jsonify(g)


@app.post("/api/sector/forecast")
def api_sector_forecast():
    body = request.get_json(silent=True) or {}
    sector, syms, years, thr, seed = _sector_args(body)
    try:
        n_sims = int(body.get("n_sims", 5000))
    except (TypeError, ValueError):
        raise DataError("n_sims must be a whole number.")
    out = _cached("forecast", (sector, tuple(syms), years, thr, n_sims, seed), lambda: gnn_forecast.run_forecast(syms, years, thr, n_sims, seed))
    return jsonify({**out, "sector": sector})


@app.post("/api/sector/backtest")
def api_sector_backtest():
    body = request.get_json(silent=True) or {}
    sector, syms, years, thr, seed = _sector_args(body)
    try:
        folds = int(body.get("folds", 5))
    except (TypeError, ValueError):
        raise DataError("folds must be a whole number.")
    if not 1 <= folds <= 8:
        raise DataError("folds must be between 1 and 8.")
    out = _cached("backtest", (sector, tuple(syms), years, thr, folds, seed), lambda: gnn_backtest.walk_forward(syms, years, thr, folds, seed=seed))
    return jsonify({**out, "sector": sector})


@app.get("/api/sector/panel.csv")
def api_sector_panel():
    from flask import Response
    sector, syms, years, _, _ = _sector_args(request.args)
    panel, reports = feat.build_panel(syms, years)
    if panel.empty:
        raise DataError("No stored history for this sector. Run: python manage.py sync")
    return Response(panel.to_csv(index=False, date_format="%Y-%m-%d"), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=psx_{sector.replace(' ', '_').replace('&', 'and')}_panel.csv"})


# ---------------- LSTM forecast (single stock, temporal patterns) and GNN vs LSTM comparison ----------------
def _lstm_call(fn):
    """Runs an LSTM request and turns every problem into a clear JSON message (never a Python traceback)."""
    from lstm import forecast as LF
    try:
        return fn(LF)
    except LF.ModelNotTrained as e:
        return jsonify({"error": str(e), "code": "not_trained"}), 404
    except DataError as e:
        return err(str(e))
    except Exception as e:                                                      # unexpected: log it, show a short message
        app.logger.exception("LSTM request failed")
        return err(f"LSTM request failed ({type(e).__name__}). See the server log.", 500)


def _lstm_args():
    sym = request.args.get("symbol", "").upper()
    try:
        h = int(request.args.get("horizon", 21))
    except ValueError:
        raise DataError("horizon must be a whole number of trading days.")
    return sym, h


@app.get("/api/lstm/stocks")
def api_lstm_stocks():
    def run(LF):
        from lstm.features import MIN_ROWS
        st = {r["symbol"]: r for r in db.status([x["ticker"] for x in data_loader.list_stocks()])}
        out = []
        for s in data_loader.list_stocks():
            r = st.get(s["ticker"], {}); n = r.get("daily_rows", 0)
            out.append({"symbol": s["ticker"], "name": s["name"], "sector": s.get("sector"), "rows": n, "years": r.get("years", 0), "eligible": n >= MIN_ROWS,
                        "models": {str(h): LF._paths(s["ticker"], h)[1].exists() for h in LF.ALLOWED_HORIZONS}})
        return jsonify({"stocks": out, "horizons": list(LF.ALLOWED_HORIZONS), "default_horizon": 21, "min_rows": MIN_ROWS, "trained": LF.list_models()})
    return _lstm_call(run)


@app.get("/api/lstm/forecast")
def api_lstm_forecast():
    def run(LF):
        sym, h = _lstm_args()
        return jsonify(LF.forecast(sym, h, int(request.args.get("n_sims", 1000)), int(request.args.get("seed", 42))))
    return _lstm_call(run)


@app.get("/api/lstm/metrics")
def api_lstm_metrics():
    def run(LF):
        sym, h = _lstm_args(); _, _, meta = LF.load_model(sym, h)
        return jsonify({"symbol": sym, "horizon_days": h, "metrics": meta["metrics"], "training": {k: v for k, v in meta.items() if k != "metrics"},
                        "note": "Test metrics come from a chronological hold-out period the model never saw. R-squared near 0 is normal for stock returns."})
    return _lstm_call(run)


@app.get("/api/lstm/status")
def api_lstm_status():
    return _lstm_call(lambda LF: jsonify(LF.model_status(*_lstm_args())))


@app.post("/api/lstm/train")
def api_lstm_train():
    def run(LF):
        b = request.get_json(silent=True) or {}
        sym, h = str(b.get("symbol", "")).upper(), int(b.get("horizon", 21)); cfg = {}
        if "epochs" in b:
            cfg["epochs"] = max(5, min(60, int(b["epochs"])))
        if "years" in b:
            cfg["years"] = max(2, min(10, float(b["years"])))
        return jsonify(LF.start_training(sym, h, **cfg)), 202
    return _lstm_call(run)


@app.get("/api/compare/gnn-lstm")
def api_compare_gnn_lstm():
    def run(LF):
        from lstm.compare import compare
        sym, h = _lstm_args()
        return jsonify(compare(sym, h, gnn_metrics=request.args.get("gnn_metrics") == "1", n_sims=int(request.args.get("n_sims", 1000))))
    return _lstm_call(run)


if __name__ == "__main__":
    if os.environ.get("SPSS_NO_COLLECTOR") != "1":
        from services import scheduler
        scheduler.start()
    app.run(debug=False, port=5000, threaded=True)
