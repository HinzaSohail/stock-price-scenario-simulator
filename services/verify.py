"""Mathematical self-check: compares simulation output with closed-form results of Geometric Brownian Motion."""
import numpy as np
from scipy.stats import norm

from models.gbm import TRADING_DAYS, simulate_gbm, theoretical_moments
from models.monte_carlo import run_monte_carlo, summarize_final_prices
from models.risk_analysis import expected_shortfall, probability_of_loss, simulated_returns, value_at_risk
from services import bars as B
from services.backtest import coverage_backtest


def analytic(s0, mu, sigma, steps, dt):
    T = steps * dt
    m, v = np.log(s0) + (mu - 0.5 * sigma ** 2) * T, sigma * np.sqrt(T)
    q = lambda p: np.exp(m + v * norm.ppf(p))
    es = lambda p: 1 - np.exp(mu * T) * norm.cdf(norm.ppf(p) - v) / p          # tail loss, as fraction of s0
    return {"T": T, "q05": q(.05), "q50": q(.5), "q95": q(.95), "ploss": norm.cdf(-(mu - .5 * sigma ** 2) * T / v),
            "var95": 1 - q(.05) / s0, "var99": 1 - q(.01) / s0, "es95": es(.05), "es99": es(.01), "mean": s0 * np.exp(mu * T)}


def run_checks(seed=2024):
    s0, mu, sigma, steps = 100.0, 0.12, 0.30, 252
    dt = 1 / TRADING_DAYS
    rows = []
    add = lambda name, exp, obs, tol: rows.append((name, exp, obs, abs(obs - exp) <= tol * max(abs(exp), 1e-12)))
    A = analytic(s0, mu, sigma, steps, dt)
    p = run_monte_carlo(s0, mu, sigma, steps, 10000, seed=seed)
    S = summarize_final_prices(p); f = p[:, -1]; r = simulated_returns(f, s0)
    big = simulate_gbm(s0, mu, sigma, steps, 200000, seed=seed)[:, -1]
    add("E[S_T] = S0*exp(mu*T)  (200,000 paths)", A["mean"], big.mean(), 0.01)
    add("Median S_T = S0*exp((mu-sigma^2/2)T)", A["q50"], np.median(big), 0.01)
    add("Var[ln(S_T/S0)] = sigma^2*T", sigma ** 2 * A["T"], np.log(big / s0).var(), 0.02)
    add("5th percentile  (10,000 paths vs formula)", A["q05"], S["percentiles"]["p5"], 0.03)
    add("50th percentile (10,000 paths vs formula)", A["q50"], S["percentiles"]["p50"], 0.03)
    add("95th percentile (10,000 paths vs formula)", A["q95"], S["percentiles"]["p95"], 0.03)
    add("Probability of loss", A["ploss"], probability_of_loss(f, s0), 0.05)
    add("VaR 95% (loss fraction)", A["var95"], value_at_risk(r, .95), 0.06)
    add("Expected Shortfall 95%", A["es95"], expected_shortfall(r, .95), 0.06)
    add("VaR 99% (loss fraction)", A["var99"], value_at_risk(r, .99), 0.08)
    add("Expected Shortfall 99%", A["es99"], expected_shortfall(r, .99), 0.08)
    same = np.array_equal(simulate_gbm(s0, mu, sigma, 30, 50, seed=5), simulate_gbm(s0, mu, sigma, 30, 50, seed=5))
    rows.append(("Same seed gives identical paths", True, same, same))
    w1 = np.percentile(run_monte_carlo(s0, mu, sigma, 10, 5000, 1, dt=B.dt_years("1m"))[:, -1], [5, 95])
    w2 = np.percentile(run_monte_carlo(s0, mu, sigma, 10, 5000, 1, dt=B.dt_years("1D"))[:, -1], [5, 95])
    add("Range width ratio 1-minute vs 1-day steps = sqrt(1/360)", np.sqrt(1 / 360), (w1[1] - w1[0]) / (w2[1] - w2[0]), 0.08)
    lp = np.diff(np.log(simulate_gbm(s0, mu, sigma, 20000, 1, seed=seed)[0]))
    sig_hat = lp.std(ddof=1) * np.sqrt(TRADING_DAYS)
    add("Estimator: sigma_hat from 20,000 simulated days", sigma, sig_hat, 0.03)
    se_mu = sigma / np.sqrt(20000 / TRADING_DAYS)
    mu_hat = lp.mean() * TRADING_DAYS + 0.5 * sig_hat ** 2
    rows.append((f"Estimator: mu_hat within 3 standard errors (SE = {se_mu:.3f})", mu, mu_hat, abs(mu_hat - mu) <= 3 * se_mu))
    path = simulate_gbm(s0, 0.08, 0.25, 3000, 1, seed=11)[0]
    dates = np.arange(len(path)).astype(str)
    bt = coverage_backtest(path, dates, horizon=21, window=504, step=5)
    rows.append(("Backtest on true GBM data: 90% range coverage near 0.90 (0.82 - 0.97)", 0.90, bt["coverage_90"], 0.82 <= bt["coverage_90"] <= 0.97))
    return rows


def report():
    rows = run_checks()
    out = ["Mathematical verification (simulation vs closed-form GBM results)", "-" * 96]
    for name, exp, obs, ok in rows:
        e = f"{exp:.4f}" if isinstance(exp, (float, np.floating)) else str(exp)
        o = f"{obs:.4f}" if isinstance(obs, (float, np.floating)) else str(obs)
        out.append(f"[{'PASS' if ok else 'FAIL'}] {name:<70} expected {e:>9}  observed {o:>9}")
    out.append("-" * 96)
    out.append(f"{sum(r[3] for r in rows)} of {len(rows)} checks passed")
    return "\n".join(out), all(r[3] for r in rows)
