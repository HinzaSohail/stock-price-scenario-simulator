"""Monte Carlo layer: runs GBM paths and summarises the distribution of outcomes."""
import numpy as np
from .gbm import simulate_gbm

ALLOWED_SIM_COUNTS = (100, 1000, 5000, 10000)
MAX_HORIZON_DAYS = 1260         # 5 trading years
PERCENTILES = (5, 25, 50, 75, 95)


def run_monte_carlo(s0, mu, sigma, horizon_days, n_sims, seed=None, dt=1.0 / 252, max_steps=MAX_HORIZON_DAYS):
    if n_sims not in ALLOWED_SIM_COUNTS:
        raise ValueError(f"Number of simulations must be one of {list(ALLOWED_SIM_COUNTS)}.")
    if not (1 <= horizon_days <= max_steps):
        raise ValueError(f"Forecast horizon must be between 1 and {max_steps} steps for this time frame.")
    return simulate_gbm(s0, mu, sigma, int(horizon_days), int(n_sims), seed, dt=dt)


def summarize_final_prices(paths):
    final = paths[:, -1]
    pct = np.percentile(final, PERCENTILES)
    return {
        "mean": float(final.mean()),
        "median": float(np.median(final)),
        "min": float(final.min()),
        "max": float(final.max()),
        "std": float(final.std(ddof=1)) if len(final) > 1 else 0.0,
        "percentiles": {f"p{p}": float(v) for p, v in zip(PERCENTILES, pct)},
    }


def percentile_bands(paths):
    """Percentile of price at every time step (for the fan chart)."""
    bands = np.percentile(paths, PERCENTILES, axis=0)
    return {f"p{p}": b.tolist() for p, b in zip(PERCENTILES, bands)}


def histogram(final_prices, bins=40):
    counts, edges = np.histogram(final_prices, bins=bins)
    return {"counts": counts.tolist(), "edges": edges.tolist()}


def scenarios(s0, summary):
    """Optimistic (95th), Central (median) and Pessimistic (5th) outcomes."""
    p = summary["percentiles"]
    out = {}
    for key, label, price in (("optimistic", "Optimistic", p["p95"]),
                              ("central", "Central", p["p50"]),
                              ("pessimistic", "Pessimistic", p["p5"])):
        out[key] = {"label": label, "price": price,
                    "change": price - s0, "change_pct": (price / s0 - 1) * 100}
    return out
