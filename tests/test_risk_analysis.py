import numpy as np
import pytest
from models.risk_analysis import (expected_shortfall, probability_of_loss, risk_report,
                                  simulated_returns, value_at_risk)


def test_probability_of_loss_simple_case():
    assert probability_of_loss([90, 95, 100, 110], 100) == 0.5      # 90 and 95 are below 100; 100 itself is not a loss


def test_var_and_es_on_known_distribution():
    r = np.arange(-50, 51) / 100.0           # returns -50% ... +50% evenly spaced
    assert value_at_risk(r, 0.95) == pytest.approx(0.45)
    tail = r[r <= -0.45]                     # -50..-45%: mean -47.5%
    assert expected_shortfall(r, 0.95) == pytest.approx(0.475)
    assert expected_shortfall(r, 0.95) >= value_at_risk(r, 0.95)


def test_99_is_riskier_than_95():
    r = np.random.default_rng(0).normal(0.0, 0.2, 20000)
    assert value_at_risk(r, 0.99) > value_at_risk(r, 0.95)
    assert expected_shortfall(r, 0.99) > expected_shortfall(r, 0.95)


def test_normal_var_close_to_theory():
    r = np.random.default_rng(1).normal(0.0, 0.1, 200_000)
    assert value_at_risk(r, 0.95) == pytest.approx(1.645 * 0.1, rel=0.02)


def test_report_structure_and_amounts():
    f = np.array([80.0, 100.0, 120.0] * 100)
    rep = risk_report(f, 100.0)
    assert rep["prob_loss"] == pytest.approx(1 / 3)
    assert rep["levels"]["95"]["var_amount"] == pytest.approx(rep["levels"]["95"]["var_pct"])  # s0 = 100
    assert simulated_returns(f, 100.0).min() == pytest.approx(-0.2)


def test_invalid_confidence():
    with pytest.raises(ValueError):
        value_at_risk([0.1, -0.1], 1.5)
