"""Risk measures computed from the simulated distribution of horizon returns.

Convention: VaR and ES are reported as POSITIVE loss fractions (0.12 = 12% of initial
price). A non-positive value means the tail quantile is not a loss.
"""
import numpy as np


def simulated_returns(final_prices, s0):
    return np.asarray(final_prices, dtype=float) / s0 - 1.0


def probability_of_loss(final_prices, s0):
    return float(np.mean(np.asarray(final_prices) < s0))


def value_at_risk(returns, confidence):
    if not 0 < confidence < 1:
        raise ValueError("Confidence level must be between 0 and 1.")
    return float(-np.percentile(returns, (1 - confidence) * 100))


def expected_shortfall(returns, confidence):
    """Average loss over the outcomes at or beyond the VaR threshold."""
    returns = np.asarray(returns, dtype=float)
    cutoff = np.percentile(returns, (1 - confidence) * 100)
    tail = returns[returns <= cutoff]
    return float(-tail.mean())


def risk_report(final_prices, s0, confidences=(0.95, 0.99)):
    r = simulated_returns(final_prices, s0)
    out = {"prob_loss": probability_of_loss(final_prices, s0),
           "expected_return_pct": float(r.mean() * 100), "levels": {}}
    for c in confidences:
        var, es = value_at_risk(r, c), expected_shortfall(r, c)
        out["levels"][f"{int(round(c * 100))}"] = {
            "var_pct": var * 100, "var_amount": var * s0,
            "es_pct": es * 100, "es_amount": es * s0}
    return out


def max_drawdown(close):
    """Largest peak-to-trough fall of a price series, as a positive fraction (0.35 = a 35% fall from a previous peak)."""
    c = np.asarray(close, dtype=float)
    c = c[np.isfinite(c)]
    if len(c) < 2:
        return 0.0
    peak = np.maximum.accumulate(c)
    return float(np.max(1.0 - c / peak))
