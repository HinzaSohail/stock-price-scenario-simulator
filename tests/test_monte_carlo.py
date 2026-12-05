import numpy as np
import pytest
from models.monte_carlo import (histogram, percentile_bands, run_monte_carlo, scenarios,
                                summarize_final_prices)


def test_fixed_seed_gives_identical_summary():
    a = summarize_final_prices(run_monte_carlo(100, 0.1, 0.25, 60, 1000, seed=5))
    b = summarize_final_prices(run_monte_carlo(100, 0.1, 0.25, 60, 1000, seed=5))
    assert a == b


def test_percentiles_are_ordered_and_bounded():
    s = summarize_final_prices(run_monte_carlo(100, 0.1, 0.25, 60, 1000, seed=5))
    p = s["percentiles"]
    assert s["min"] <= p["p5"] <= p["p25"] <= p["p50"] <= p["p75"] <= p["p95"] <= s["max"]
    assert p["p50"] == pytest.approx(s["median"])


def test_scenarios_use_5_50_95_percentiles():
    s = summarize_final_prices(run_monte_carlo(100, 0.1, 0.25, 60, 1000, seed=5))
    sc = scenarios(100, s)
    assert sc["optimistic"]["price"] == s["percentiles"]["p95"]
    assert sc["pessimistic"]["price"] == s["percentiles"]["p5"]
    assert sc["central"]["change_pct"] == pytest.approx((s["median"] / 100 - 1) * 100)


def test_bands_and_histogram_consistent():
    paths = run_monte_carlo(100, 0.1, 0.25, 30, 1000, seed=3)
    b = percentile_bands(paths)
    assert len(b["p50"]) == 31 and b["p50"][0] == pytest.approx(100)
    h = histogram(paths[:, -1])
    assert sum(h["counts"]) == 1000


@pytest.mark.parametrize("n, d", [(123, 30), (1000, 0), (1000, 5000), (10 ** 6, 30)])
def test_excessive_or_invalid_requests_rejected(n, d):
    with pytest.raises(ValueError):
        run_monte_carlo(100, 0.1, 0.2, d, n)
