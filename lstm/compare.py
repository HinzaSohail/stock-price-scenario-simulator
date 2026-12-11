"""GNN vs LSTM for one stock. Both models stay independent (no ensemble): the page shows both forecasts and their validation numbers side by side.
GNN validation numbers come from a cached, deliberately light walk-forward run (3 folds): the full 5-fold run is memory-hungry on small servers."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

from gnn.backtest import walk_forward
from gnn.forecast import DISCLAIMER, MIN_COMPANIES, run_forecast
from lstm import forecast as LF
from services import sectors
from services.data_cleaning import DataError

EXPLAIN = {"GNN": "Learns relationships between companies of one sector (a graph of return correlations) and forecasts all of them together.",
           "LSTM": "Learns temporal patterns from one stock's own last 60 trading days of prices, volume, returns and volatility."}
_gnn_lock = threading.Lock()


def sector_of(symbol: str) -> str:
    for sec, stocks in sectors.sector_map().items():
        if any(s["ticker"] == symbol for s in stocks):
            return sec
    raise DataError(f"{symbol} has no sector in data/stocks.json.")


def _gnn_cache_path(sector):
    return LF.model_dir() / f"gnn_metrics_{sector.replace(' ', '_').replace('&', 'and')}.json"


def gnn_validation(sector: str, compute: bool = False) -> dict | None:
    """Cached walk-forward metrics of the GNN for a sector; computed only when asked (one at a time)."""
    p = _gnn_cache_path(sector)
    if p.exists():
        return json.loads(p.read_text())
    if not compute:
        return None
    if not _gnn_lock.acquire(blocking=False):
        raise DataError("The GNN validation is already being computed. Try again in a minute.")
    try:
        syms = [s["ticker"] for s in sectors.members(sector)]
        r = walk_forward(syms, years=5, threshold=0.6, n_folds=3, epochs=80, seed=0)
        out = {"computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_folds": 3, "years": 5, "models": r["models"], "per_company": r["per_company"],
               "folds": r["folds"], "note": "3-fold walk-forward over the last years of data; the LSTM test period differs, so compare the numbers only as a rough guide."}
        p.write_text(json.dumps(out)); return out
    finally:
        _gnn_lock.release()


def compare(symbol: str, horizon: int = 21, gnn_metrics: bool = False, n_sims: int = 1000, seed: int = 42) -> dict:
    symbol = symbol.upper(); sector = sector_of(symbol); res = {"symbol": symbol, "sector": sector, "horizon_days": horizon, "explain": EXPLAIN, "disclaimer": DISCLAIMER}
    try:
        L = LF.forecast(symbol, horizon, n_sims, seed)
        res["current_price"] = L["current_price"]
        res["lstm"] = {"available": True, "predicted_price": L["predicted_price"], "expected_return_pct": L["expected_return_pct"], "risk_level": L["risk_level"], "interval": L["interval"],
                       "metrics": {"mae": L["metrics"]["lstm"]["mae"], "rmse": L["metrics"]["lstm"]["rmse"], "mape": L["metrics"]["lstm"]["mape"], "directional_accuracy": L["metrics"]["lstm"]["directional_accuracy"],
                                   "r2": L["metrics"]["lstm"]["r2"], "naive_mape": L["metrics"]["naive_no_change"]["mape"], "period": f"{L['training']['test_start']} to {L['training']['test_end']}"}}
    except LF.ModelNotTrained as e:
        res["lstm"] = {"available": False, "message": str(e), "code": "not_trained"}
    try:
        syms = [s["ticker"] for s in sectors.members(sector)]
        if len(syms) < MIN_COMPANIES:
            raise DataError(f"The GNN needs at least {MIN_COMPANIES} companies in a sector; {sector} has {len(syms)}.")
        g = run_forecast(syms, years=5, threshold=0.6, n_sims=n_sims, seed=seed)
        c = next((x for x in g["companies"] if x["symbol"] == symbol), None)
        if c is None:
            raise DataError(f"{symbol} could not be used in the {sector} graph (missing data): " + " | ".join(g["warnings"][:2]))
        res.setdefault("current_price", c["price"])
        gv = gnn_validation(sector, compute=gnn_metrics); pc = (gv or {}).get("per_company", {}).get(symbol, {})
        agg = next((m for m in (gv or {}).get("models", []) if m["name"].startswith("GNN (graph)")), None)
        res["gnn"] = {"available": True, "predicted_price": c["expected_price"], "expected_return_pct": c["expected_return_pct"], "risk_level": c["risk_level"], "interval": c["interval"],
                      "metrics": None if gv is None else {"mape": pc.get("GNN (graph)", {}).get("mape"), "directional_accuracy": pc.get("GNN (graph)", {}).get("directional_accuracy"),
                                                           "naive_mape": pc.get("Naive (no change)", {}).get("mape"), "sector_mae": agg and agg["mae"], "sector_rmse": agg and agg["rmse"], "note": gv["note"]},
                      "metrics_available": gv is not None}
    except DataError as e:
        res["gnn"] = {"available": False, "message": str(e)}
    if res.get("gnn", {}).get("available") and res.get("lstm", {}).get("available"):
        a, b = res["gnn"]["expected_return_pct"], res["lstm"]["expected_return_pct"]
        res["agreement"] = {"same_direction": (a >= 0) == (b >= 0), "difference_pct_points": abs(a - b)}
    return res
