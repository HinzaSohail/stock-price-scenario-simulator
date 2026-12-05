import numpy as np
import pytest
from models.gbm import simulate_gbm, theoretical_moments

S0, MU, SIG, DAYS = 100.0, 0.12, 0.30, 252


def test_shape_and_initial_price():
    p = simulate_gbm(S0, MU, SIG, 50, 200, seed=1)
    assert p.shape == (200, 51) and np.all(p[:, 0] == S0)


def test_prices_stay_positive():
    assert np.all(simulate_gbm(S0, MU, 0.9, 252, 500, seed=2) > 0)


def test_seed_reproducible_and_different_seeds_differ():
    a, b, c = (simulate_gbm(S0, MU, SIG, 30, 50, seed=s) for s in (7, 7, 8))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_zero_volatility_is_deterministic_exponential_growth():
    p = simulate_gbm(S0, MU, 0.0, DAYS, 3, seed=1)
    assert np.allclose(p[:, -1], S0 * np.exp(MU * 1.0))


def test_expected_final_price_matches_theory():
    """E[S_T] = S0 * exp(mu T)."""
    f = simulate_gbm(S0, MU, SIG, DAYS, 100_000, seed=42)[:, -1]
    assert f.mean() == pytest.approx(theoretical_moments(S0, MU, SIG, DAYS)["mean_price"], rel=0.01)


def test_log_return_mean_and_variance_match_theory():
    f = simulate_gbm(S0, MU, SIG, DAYS, 100_000, seed=43)[:, -1]
    lr, th = np.log(f / S0), theoretical_moments(S0, MU, SIG, DAYS)
    assert lr.mean() == pytest.approx(th["log_return_mean"], abs=0.01)
    assert lr.var() == pytest.approx(th["log_return_var"], rel=0.02)


@pytest.mark.parametrize("args", [(-1, MU, SIG, 10, 10), (S0, MU, -0.1, 10, 10), (S0, MU, SIG, 0, 10),
                                  (S0, MU, SIG, 10, 0), (S0, float("nan"), SIG, 10, 10)])
def test_invalid_inputs_rejected(args):
    with pytest.raises(ValueError):
        simulate_gbm(*args)
