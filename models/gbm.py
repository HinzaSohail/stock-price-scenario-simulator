"""Geometric Brownian Motion engine.

    S(t + dt) = S(t) * exp[(mu - 0.5*sigma^2) * dt + sigma * sqrt(dt) * Z],   Z ~ N(0, 1)

mu and sigma are ANNUALISED; dt is measured in years (1/252 for one trading day).
"""
import numpy as np

TRADING_DAYS = 252


def validate_inputs(s0, mu, sigma, horizon_days, n_paths):
    for name, v in (("initial price", s0), ("expected return", mu), ("volatility", sigma)):
        if v is None or not np.isfinite(v):
            raise ValueError(f"{name.capitalize()} must be a finite number.")
    if s0 <= 0:
        raise ValueError("Initial price must be greater than zero.")
    if sigma < 0:
        raise ValueError("Volatility cannot be negative.")
    if not isinstance(horizon_days, (int, np.integer)) or horizon_days < 1:
        raise ValueError("Simulation period must be a whole number of days (at least 1).")
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("Number of simulations must be a positive whole number.")


def simulate_gbm(s0, mu, sigma, horizon_days, n_paths, seed=None, dt=1.0 / TRADING_DAYS):
    """Return an array of shape (n_paths, horizon_days + 1); column 0 is the initial price.

    Fully vectorised: all normal shocks are drawn in one call and the log-price
    increments are accumulated with a cumulative sum.
    """
    validate_inputs(s0, mu, sigma, horizon_days, n_paths)
    rng = np.random.default_rng(seed)
    drift = (mu - 0.5 * sigma ** 2) * dt
    paths = np.empty((n_paths, horizon_days + 1))
    paths[:, 0] = 0.0
    z = rng.standard_normal((n_paths, horizon_days))
    z *= sigma * np.sqrt(dt)                  # in-place operations keep memory use low for long horizons
    z += drift
    np.cumsum(z, axis=1, out=paths[:, 1:])
    np.exp(paths, out=paths)
    paths *= s0
    return paths


def theoretical_moments(s0, mu, sigma, horizon_days, dt=1.0 / TRADING_DAYS):
    """Closed-form properties of GBM at horizon T = horizon_days * dt (used for verification)."""
    t = horizon_days * dt
    return {
        "mean_price": s0 * np.exp(mu * t),
        "median_price": s0 * np.exp((mu - 0.5 * sigma ** 2) * t),
        "log_return_mean": (mu - 0.5 * sigma ** 2) * t,
        "log_return_var": sigma ** 2 * t,
    }
