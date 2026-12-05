from datetime import datetime
from unittest.mock import patch
import pytest
from app import app
from services.data_cleaning import DataError
from services.live_quote import PKT, market_status, parse_intraday


def test_parse_intraday_picks_latest_tick_either_order_and_ms_timestamps():
    rows = [[1_700_000_300, 101.5, 10], [1_700_000_100, 99.0, 5], [1_700_000_200, 103.0, 7]]
    for data in (rows, rows[::-1], [[t * 1000, p, v] for t, p, v in rows]):
        q = parse_intraday({"data": data})
        assert q["price"] == 101.5 and q["day_high"] >= 103.0 and q["day_low"] <= 99.0


def test_parse_intraday_rejects_empty_and_garbage():
    for bad in ({"data": []}, {"data": [["x", "y"]]}, {"data": [[1700000000, -5]]}, []):
        with pytest.raises(DataError):
            parse_intraday(bad)


def test_market_status_hours():
    assert market_status(datetime(2026, 11, 25, 10, 0, tzinfo=PKT)) == "open"     # Wednesday
    assert market_status(datetime(2026, 11, 25, 16, 0, tzinfo=PKT)) == "closed"
    assert market_status(datetime(2026, 11, 28, 11, 0, tzinfo=PKT)) == "closed"   # Saturday


def test_quote_endpoint_rejects_non_psx_and_unknown():
    c = app.test_client()
    assert c.get("/api/quote?id=sample").status_code == 400
    assert c.get("/api/quote?id=psx:NOPE").status_code == 400


def test_quote_endpoint_returns_change_vs_history():
    fake = {"ticker": "MEBL", "price": 110.0, "as_of": "x", "as_of_date": "2099-01-01", "market": "open",
            "source": "test", "day_high": 111.0, "day_low": 109.0}
    import pandas as pd
    df = pd.DataFrame({"Date": pd.to_datetime(["2098-12-30", "2098-12-31"]), "Close": [100.0, 105.0]})
    with patch("app.get_live_quote", return_value=fake), patch("app.data_loader.load_dataset", return_value=(df, {})):
        q = app.test_client().get("/api/quote?id=psx:MEBL").get_json()
    assert q["prev_close"] == 105.0 and abs(q["change_pct"] - (110 / 105 - 1) * 100) < 1e-9


SAMPLE_PAGE = """<html><head><script>var x = 'Rs.1.00 2 (3%)';</script></head><body>
<div>MII30</div><div>23,411.99</div><div>165.74</div><div>(0.71%)</div>
<h1>Meezan Bank Limited</h1><div class="p">Rs.551.39</div><div>6.26</div><div>(1.15%)</div>
<div>^ As of Tue, Nov 24, 2026 3:48 PM</div>
<div>Open</div><div>547.90</div><div>High</div><div>554.90</div><div>Low</div><div>547.90</div>
<div>Volume</div><div>335,722</div><div>LDCP</div><div>545.13</div>
<div>Last update: Tue, Nov 24, 2026 3:35 PM</div><div>Open</div><div>548.00</div></body></html>"""


def test_parse_company_page_extracts_quote():
    from services.live_quote import parse_company_page, _to_pkt
    q = parse_company_page(SAMPLE_PAGE)
    assert q["price"] == 551.39 and q["ldcp"] == 545.13 and q["open"] == 547.90
    assert q["day_high"] == 554.90 and q["day_low"] == 547.90 and q["volume"] == 335722
    assert abs(q["change"] - (551.39 - 545.13)) < 1e-9
    dt = _to_pkt(q["as_of_epoch"])
    assert (dt.year, dt.month, dt.day, dt.hour, dt.minute) == (2026, 11, 24, 15, 48)


def test_parse_company_page_negative_change_and_failures():
    from services.live_quote import parse_company_page
    neg = SAMPLE_PAGE.replace("<div>6.26</div><div>(1.15%)</div>", "<div>-6.26</div><div>(-1.15%)</div>")
    assert parse_company_page(neg)["price"] == 551.39
    for bad in ("<html>nothing here</html>", "<div>Rs.10.00</div><div>1.00</div><div>(1.0%)</div>"):
        with pytest.raises(DataError):
            parse_company_page(bad)


def test_quote_endpoint_uses_portal_ldcp_for_change():
    fake = {"ticker": "MEBL", "price": 551.39, "as_of": "x", "as_of_date": "2026-11-24", "market": "closed",
            "source": "test", "day_high": 554.9, "day_low": 547.9, "ldcp": 545.13}
    with patch("app.get_live_quote", return_value=fake):
        q = app.test_client().get("/api/quote?id=psx:MEBL").get_json()
    assert q["prev_close"] == 545.13 and abs(q["change_pct"] - (551.39 / 545.13 - 1) * 100) < 1e-9


MW_PAGE = """<table><tr><td>SYMBOL</td></tr><tr><td>MEBL</td><td>0807</td><td>ALLSHR,BKTI,KSE100</td><td>536.21</td>
<td>534.50</td><td>556.90</td><td>527.00</td><td>554.09</td><td>17.88</td><td>3.34%</td><td>1,203,940</td></tr>
<tr><td>FFC</td><td>0804</td><td>ALLSHR</td><td>100.00</td><td>100.00</td><td>101.00</td><td>99.00</td><td>99.50</td><td>-0.50</td><td>-0.50%</td><td>5,000</td></tr></table>"""


def test_parse_market_watch_rows():
    from services.live_quote import parse_market_watch
    q = parse_market_watch(MW_PAGE, "MEBL")
    assert q["price"] == 554.09 and q["ldcp"] == 536.21 and q["day_high"] == 556.9 and q["volume"] == 1203940
    f = parse_market_watch(MW_PAGE, "FFC")
    assert f["price"] == 99.5 and f["change"] == pytest.approx(-0.5)
    with pytest.raises(DataError):
        parse_market_watch(MW_PAGE, "LUCK")


def test_watchlist_endpoint_mixes_success_and_errors():
    def fake(ticker, stock):
        if ticker == "FFC":
            raise DataError("nope")
        return {"price": 110.0, "ldcp": 100.0, "market": "open", "as_of": "x"}
    with patch("app.get_live_quote", side_effect=fake):
        items = app.test_client().get("/api/watchlist").get_json()["items"]
    by = {i["ticker"]: i for i in items}
    assert by["MEBL"]["change_pct"] == pytest.approx(10.0) and "error" in by["FFC"] and len(items) == len(__import__('services.data_loader', fromlist=['x']).list_stocks())


def test_dataset_payload_has_ohlc_series_and_5y_horizon():
    d = app.test_client().get("/api/dataset?id=sample").get_json()
    s = d["series"]
    assert s["has_ohlc"] is True and len(s["open"]) == len(s["close"]) == len(s["volume"])
    from models.monte_carlo import run_monte_carlo
    assert run_monte_carlo(100, 0.1, 0.2, 1260, 100, seed=1).shape == (100, 1261)
    r = app.test_client().post("/api/simulate", json={"dataset_id": "sample", "days": 1261, "n_sims": 100})
    assert r.status_code == 400
