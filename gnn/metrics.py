"""Forecast accuracy metrics, always computed from real predictions (never filled in)."""
import numpy as np


def price_metrics(price_true, price_pred, ret_true, ret_pred):
    pt, pp = np.asarray(price_true, float), np.asarray(price_pred, float)
    err = pp - pt
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "mape": float(np.mean(np.abs(err) / np.abs(pt)) * 100)}
    rt, rp = np.asarray(ret_true, float), np.asarray(ret_pred, float)
    nz = rp != 0                                          # a model that always says "no change" has no direction
    out["directional_accuracy"] = float(np.mean(np.sign(rp[nz]) == np.sign(rt[nz])) * 100) if nz.any() else None
    out["rmse_return_pct"] = float(np.sqrt(np.mean((rp - rt) ** 2)) * 100)
    return out
