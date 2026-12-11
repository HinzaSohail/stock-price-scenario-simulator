"""Sector forecast: correlation graph -> GNN next-month return -> Monte Carlo scenarios -> risk -> ranking.
The GNN supplies the expected next-month return; the existing GBM/Monte Carlo/risk code turns it into a price range and risk."""
import numpy as np

from gnn.dataset import HORIZON, Scaler, build_dataset, labelled_rows
from gnn.graph import corr_matrix, graph_payload, adjacency, row_normalise
from gnn.model import GraphSAGE
from models.monte_carlo import ALLOWED_SIM_COUNTS, percentile_bands, run_monte_carlo, summarize_final_prices
from models.risk_analysis import max_drawdown, risk_report
from services import bars as B
from services import features
from services.data_cleaning import DataError
from services.stock_analysis import analyze

MIN_COMPANIES = 3
MIN_LABELLED_ROWS = 150
MAX_TRAIN_ROWS = 1500                  # long histories (e.g. 19 years) are sub-sampled evenly so training stays fast on a free CPU
DISCLAIMER = ("Model-based forecast / scenario estimate. Not guaranteed future performance. "
              "Historical data and model outputs do not guarantee future market performance.")


def risk_level(vol):
    return "Low" if vol < 0.25 else "Medium" if vol < 0.40 else "High"


def split_rows(rows, horizon, val_frac=0.2, min_val=40):
    """Chronological split with an embargo: a training row's target looks `horizon` days ahead, so training rows whose target
    window reaches the validation period are removed (no leakage)."""
    n_val = max(min_val, int(val_frac * len(rows)))
    val = rows[-n_val:]
    train = rows[:-n_val]
    train = train[train + horizon <= val[0]]
    return train, val


def graph_from_rows(ds, rows, threshold):
    ret = ds["X"][rows, :, 0]                              # feature 0 = daily log return
    corr = corr_matrix(ret)
    return corr, adjacency(corr, threshold)


def prepare(symbols, years, horizon=HORIZON):
    dfs, reports = features.load_many(symbols, years)
    if len(dfs) < MIN_COMPANIES:
        bad = "; ".join(r["message"] for r in reports if r["status"] != "ok")
        raise DataError(f"At least {MIN_COMPANIES} companies with stored history are needed, got {len(dfs)}. {bad}")
    ds = build_dataset(dfs, horizon)
    rows = labelled_rows(ds)
    if len(rows) < MIN_LABELLED_ROWS:
        raise DataError(f"Not enough common history: {len(rows)} usable days (need {MIN_LABELLED_ROWS}). Try a longer period or fewer companies.")
    return dfs, reports, ds, rows


def thin(rows, cap=MAX_TRAIN_ROWS):
    """Keep at most `cap` rows, evenly spread in time (chronological order is preserved)."""
    if len(rows) <= cap:
        return rows
    return rows[np.linspace(0, len(rows) - 1, cap).astype(int)]


def fit_gnn(ds, train, val, threshold, hidden, epochs, seed, use_graph=True):
    """Fit on `train`, early-stop on `val`. Scaler and graph use TRAINING rows only. Returns (model, scaler, A_norm, info)."""
    corr, A = graph_from_rows(ds, train, threshold)                  # graph from ALL training days
    train = thin(train)
    sc = Scaler().fit(ds["X"][train], ds["y"][train])
    An = row_normalise(A) if use_graph else np.zeros_like(A)
    model = GraphSAGE(ds["X"].shape[2], hidden=hidden, dropout=0.2, seed=seed)
    info = model.fit(sc.x(ds["X"][train]), sc.y(ds["y"][train]), An, sc.x(ds["X"][val]), sc.y(ds["y"][val]), epochs=epochs, patience=15, seed=seed)
    return model, sc, An, corr, info


def run_forecast(symbols, years=5, threshold=0.6, n_sims=5000, seed=42, horizon=HORIZON, hidden=16, epochs=150):
    if n_sims not in ALLOWED_SIM_COUNTS:
        raise DataError(f"Number of simulations must be one of {list(ALLOWED_SIM_COUNTS)}.")
    dfs, reports, ds, rows = prepare(symbols, years, horizon)
    names, N = ds["names"], len(ds["names"])
    warnings = [f"{r['symbol']}: {r['message']}" for r in reports if r["status"] != "ok"]
    if ds["dropped_features"]:
        warnings.append("Features dropped because they were mostly missing (not filled with fake values): " + ", ".join(ds["dropped_features"]))
    if ds["dates_dropped"]:
        warnings.append(f"{ds['dates_dropped']} dates were not used because not every selected company has a price on them.")
    # 1) model selection split (chronological, with embargo)
    if len(rows) < 400:
        warnings.append(f"Short training window ({len(rows)} usable days): the forecast is unstable. Prefer 3 years or more.")
    train, val = split_rows(rows, horizon)
    model, sc, An, _, info = fit_gnn(ds, train, val, threshold, hidden, epochs, seed)
    pred_val = sc.inv_y(model.predict(sc.x(ds["X"][val]), An))
    resid = (ds["y"][val] - pred_val)                       # out-of-sample errors in log-return units, shape (val, N)
    q05, q95 = np.percentile(resid, 5, axis=0), np.percentile(resid, 95, axis=0)
    # 2) final model on all labelled rows, same number of epochs, graph from all data
    corr, A = graph_from_rows(ds, rows, threshold); An2 = row_normalise(A)
    rows_t = thin(rows); sc2 = Scaler().fit(ds["X"][rows_t], ds["y"][rows_t])
    final = GraphSAGE(ds["X"].shape[2], hidden=hidden, dropout=0.2, seed=seed)
    final.fit(sc2.x(ds["X"][rows_t]), sc2.y(ds["y"][rows_t]), An2, epochs=max(5, info["best_epoch"]), seed=seed)
    origin = int(np.where(ds["row_ok"])[0][-1])
    if origin != len(ds["dates"]) - 1:
        warnings.append(f"The latest day has incomplete features; the forecast starts from {ds['dates'][origin].date()}.")
    r_hat = sc2.inv_y(final.predict(sc2.x(ds["X"][origin:origin + 1]), An2))[0]       # next-month log return per company
    T = horizon / 252.0
    last = ds["dates"][origin]; times = B.future_times(last, "1D", horizon)
    out = []
    for i, s in enumerate(names):
        df = dfs[s]; st = analyze(df); s0 = float(ds["close"][origin, i]); sigma = st["gbm_sigma"]
        mu_g = r_hat[i] / T + 0.5 * sigma ** 2              # drift whose mean log growth equals the GNN forecast
        paths = run_monte_carlo(s0, mu_g, sigma, horizon, n_sims, seed + i)
        sm, bands, rk = summarize_final_prices(paths), percentile_bands(paths), risk_report(paths[:, -1], s0)
        gbm_r = (st["gbm_mu"] - 0.5 * sigma ** 2) * T
        lv = rk["levels"]
        out.append({"symbol": s, "name": next(r["name"] for r in reports if r["symbol"] == s), "last_date": str(last.date()), "price": s0,
                    "gnn_log_return": float(r_hat[i]), "expected_return_pct": float((np.exp(r_hat[i]) - 1) * 100), "expected_price": float(s0 * np.exp(r_hat[i])),
                    "interval": {"low": float(s0 * np.exp(r_hat[i] + q05[i])), "high": float(s0 * np.exp(r_hat[i] + q95[i])), "basis": "5th-95th percentile of out-of-sample validation errors"},
                    "mc": {**{k: v for k, v in sm["percentiles"].items()}, "mean": sm["mean"]},
                    "risk": {"prob_loss": rk["prob_loss"] * 100, "var95": lv["95"]["var_pct"], "es95": lv["95"]["es_pct"], "var99": lv["99"]["var_pct"],
                             "es99": lv["99"]["es_pct"], "volatility": sigma * 100, "max_drawdown": max_drawdown(df["Close"].values) * 100},
                    "risk_level": risk_level(sigma),
                    "gbm": {"expected_return_pct": float((np.exp(gbm_r) - 1) * 100), "expected_price": float(s0 * np.exp(gbm_r)), "mu": st["gbm_mu"] * 100},
                    "bands": {k: v for k, v in bands.items()}, "times": times,
                    "history": {"dates": [d.strftime("%Y-%m-%d") for d in df["Date"].iloc[-130:]], "close": [round(float(v), 4) for v in df["Close"].iloc[-130:]]}})
    # ranking: expected return (high = good), risk (low VaR = good), risk-adjusted (return / horizon volatility)
    for key, fn, rev in (("return", lambda c: c["expected_return_pct"], True), ("risk", lambda c: c["risk"]["var95"], False),
                         ("risk_adjusted", lambda c: c["gnn_log_return"] / (c["risk"]["volatility"] / 100 * np.sqrt(T)), True)):
        for rank, c in enumerate(sorted(out, key=fn, reverse=rev), 1):
            c.setdefault("rank", {})[key] = rank
    for c in out:
        c["rank"]["overall"] = float(round(np.mean(list(c["rank"].values())), 2))
    return {"companies": out, "graph": graph_payload(corr, names, threshold, {r["symbol"]: r["name"] for r in reports}), "reports": reports, "warnings": warnings,
            "training": {"horizon_days": horizon, "features": ds["features"], "common_days": int(len(ds["dates"])), "labelled_rows": int(len(rows)),
                         "train_rows": int(len(train)), "val_rows": int(len(val)), "train_end": str(ds["dates"][train[-1]].date()), "val_start": str(ds["dates"][val[0]].date()),
                         "val_end": str(ds["dates"][val[-1]].date()), "epochs_run": info["epochs_run"], "best_epoch": info["best_epoch"],
                         "train_mse": info["train_mse"], "val_mse": info["val_mse"], "hidden": hidden, "architecture": "2-layer GraphSAGE (mean aggregator), NumPy, dropout 0.2, early stopping",
                         "origin_date": str(last.date()), "n_sims": n_sims, "seed": seed},
            "disclaimer": DISCLAIMER}
