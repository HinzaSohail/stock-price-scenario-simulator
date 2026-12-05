"""Walk-forward backtest and model comparison: GNN vs GBM (existing model) vs simple baselines.

For every fold the models are trained ONLY on rows whose targets are already known before the first test day
(embargo of `horizon` days), then predict the next-month return for each test day. Metrics are computed from those predictions.
"""
import numpy as np
import pandas as pd

from gnn.dataset import HORIZON, Scaler, labelled_rows
from gnn.forecast import fit_gnn, graph_from_rows, prepare, split_rows, thin
from gnn.metrics import price_metrics
from services.data_cleaning import DataError

try:
    from sklearn.ensemble import RandomForestRegressor
except Exception:                                           # scikit-learn is optional
    RandomForestRegressor = None

MODELS = ["GNN (graph)", "GNN (no edges)", "GBM (existing)", "Random Forest", "Ridge regression", "Naive (no change)"]


def ridge_fit_predict(Xtr, ytr, Xte, alpha=1.0):
    mu = ytr.mean(); A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    w = np.linalg.solve(A, Xtr.T @ (ytr - mu))
    return Xte @ w + mu


def walk_forward(symbols, years=5, threshold=0.6, n_folds=5, span=63, min_train=400, hidden=16, epochs=120, seed=0, horizon=HORIZON):
    dfs, reports, ds, rows = prepare(symbols, years, horizon)
    n = len(rows)
    folds_n = min(n_folds, (n - min_train) // span)
    if folds_n < 1:
        raise DataError(f"Not enough history for a walk-forward test: {n} usable days, need at least {min_train + span}.")
    X, y, close, N = ds["X"], ds["y"], ds["close"], len(ds["names"])
    ret1 = pd.DataFrame(X[:, :, 0])                                       # daily log returns known at each day
    gbm_rate = ret1.rolling(756, min_periods=120).mean().to_numpy()       # trailing mean log return (uses days <= t only)
    preds = {m: [] for m in MODELS}; truth, p0, meta, fold_info = [], [], [], []
    for k in range(folds_n):
        te_end = n - (folds_n - 1 - k) * span; te_start = te_end - span
        test, boundary = rows[te_start:te_end], rows[te_start]
        cand = rows[:te_start]; cand = cand[cand + horizon <= boundary]    # embargo: training targets end before the first test day
        train, val = split_rows(cand, horizon, val_frac=0.15, min_val=30)
        assert train.max() + horizon <= val.min() and val.max() + horizon <= boundary    # leakage guard
        model, sc, An, _, info = fit_gnn(ds, train, val, threshold, hidden, epochs, seed + k)
        model0, sc0, An0, _, _ = fit_gnn(ds, train, val, threshold, hidden, epochs, seed + k, use_graph=False)
        Xt = sc.x(X[test]); r_gnn = sc.inv_y(model.predict(Xt, An)); r_ng = sc0.inv_y(model0.predict(sc0.x(X[test]), An0))
        trval = thin(np.concatenate([train, val])); scl = Scaler().fit(X[trval], y[trval])
        flat = lambda a: scl.x(a).reshape(-1, X.shape[2])
        r_ridge = ridge_fit_predict(flat(X[trval]), y[trval].reshape(-1), flat(X[test])).reshape(len(test), N)
        if RandomForestRegressor is not None:
            rf = RandomForestRegressor(n_estimators=60, max_depth=6, min_samples_leaf=20, n_jobs=1, random_state=seed + k)
            rf.fit(flat(X[trval]), y[trval].reshape(-1)); r_rf = rf.predict(flat(X[test])).reshape(len(test), N)
        else:
            r_rf = np.full((len(test), N), np.nan)
        r_gbm = horizon * np.nan_to_num(gbm_rate[test])
        for m, r in zip(MODELS, (r_gnn, r_ng, r_gbm, r_rf, r_ridge, np.zeros((len(test), N)))):
            preds[m].append(r)
        truth.append(y[test]); p0.append(close[test]); meta.append(np.repeat(test[:, None], N, axis=1))
        fold_info.append({"fold": k + 1, "train_start": str(ds["dates"][train[0]].date()), "train_end": str(ds["dates"][train[-1]].date()),
                          "test_start": str(ds["dates"][test[0]].date()), "test_end": str(ds["dates"][test[-1]].date()), "n_train": int(len(train)),
                          "n_val": int(len(val)), "n_test": int(len(test)), "epochs": info["best_epoch"], "val_mse": info["val_mse"]})
    R = np.concatenate(truth); P0 = np.concatenate(p0)
    models, per_company, unavailable = [], {s: {} for s in ds["names"]}, []
    for m in MODELS:
        rp = np.concatenate(preds[m])
        if np.isnan(rp).all():
            unavailable.append(f"{m}: scikit-learn is not installed (pip install scikit-learn)"); continue
        pm = price_metrics(P0 * np.exp(R), P0 * np.exp(rp), R, rp)
        models.append({"name": m, **pm})
        for j, s in enumerate(ds["names"]):
            q = price_metrics(P0[:, j] * np.exp(R[:, j]), P0[:, j] * np.exp(rp[:, j]), R[:, j], rp[:, j])
            per_company[s][m] = {"mape": q["mape"], "directional_accuracy": q["directional_accuracy"]}
    return {"models": models, "folds": fold_info, "per_company": per_company, "n_test_samples": int(R.size), "horizon_days": horizon,
            "base_rate_up_pct": float(np.mean(R > 0) * 100), "companies": ds["names"], "unavailable": unavailable,
            "warnings": [f"{r['symbol']}: {r['message']}" for r in reports if r["status"] != "ok"],
            "leakage_controls": ("Chronological walk-forward folds; training rows are removed if their 21-day target reaches the test period (embargo); "
                                 "scaler, correlation graph and models are fitted on training rows only; the GBM baseline uses only returns up to each test day."),
            "note": "Metrics are in price units (PKR) for MAE/RMSE, so expensive stocks weigh more; MAPE and directional accuracy are scale-free. "
                    "A model that does not beat 'Naive (no change)' on these metrics has no demonstrated predictive value on this data."}
