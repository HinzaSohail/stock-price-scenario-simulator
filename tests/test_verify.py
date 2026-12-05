from services.verify import run_checks


def test_simulation_matches_closed_form_gbm_results():
    rows = run_checks()
    failed = [r[0] for r in rows if not r[3]]
    assert not failed, failed
