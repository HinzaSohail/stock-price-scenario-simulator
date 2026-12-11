"""LSTM evaluation metrics, always computed from real predictions. Reuses the GNN price metrics and adds R-squared."""
from __future__ import annotations

import numpy as np

from gnn.metrics import price_metrics


def regression_metrics(price_true, price_pred, ret_true, ret_pred) -> dict:
    """MAE, RMSE, MAPE (price level), directional accuracy and R-squared of the predicted RETURNS.
    R-squared near 0 (or negative) is normal for stock returns: they are very hard to predict."""
    out = price_metrics(price_true, price_pred, ret_true, ret_pred)
    rt, rp = np.asarray(ret_true, float), np.asarray(ret_pred, float)
    sst = float(np.sum((rt - rt.mean()) ** 2))
    out["r2"] = float(1.0 - np.sum((rt - rp) ** 2) / sst) if sst > 0 else None
    out["n"] = int(len(rt))
    return out
