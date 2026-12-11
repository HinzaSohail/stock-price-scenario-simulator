# ScenarioSim: PSX Terminal + Future Range Forecast

A PSX-style market terminal with a **Monte Carlo / Geometric Brownian Motion forecast range** on the chart.
Free and open-source only. Forecast ranges are hypothetical scenarios, **not predictions or investment advice**.

## Architecture (frontend and backend are separate)
```
frontend/   plain HTML + CSS + JS (talks only to /api/*). js/config.js sets the API address.
backend:
  app.py            Flask JSON API (+ serves frontend/ so one command runs everything)
  models/           pure maths: gbm.py, monte_carlo.py, risk_analysis.py
  services/         db.py (SQLite), ingest.py + scheduler.py (data collector), live_quote.py, bars.py (timeframes),
                    backtest.py, data_loader.py, report_generator.py
  data/market.db    SQLite: daily_bars, ticks (created automatically)
  manage.py         CLI: sync / ticks / status
```
Host separately: run `python app.py` (API on :5000), then inside `frontend/` run `python -m http.server 8080`
and set `window.API_BASE = 'http://127.0.0.1:5000'` in `frontend/js/config.js`. The API allows cross-origin reads.

## v10 upgrade: data preservation, sector GNN, animated dashboard
* **Master dataset is never replaced.** `python manage.py sync` downloads newer data and MERGES it: stored rows stay, same-date rows are updated,
  a missing new value never erases a stored one, and an update is refused if the new data disagree with the stored closes. A backup copy of
  `data/market.db` is made in `data/backups/` before every update (once per 12 h). History can only grow.
  `python manage.py audit` reports earliest/latest date, rows, gaps, duplicates and columns per company; `python manage.py import-db OLD\\data\\market.db`
  merges an older database into this one (see `UPGRADE_GUIDE.md`).
* **20 companies in 4 sectors** (`data/stocks.json`; your original 7 are unchanged): Banking (10), Cement, Oil & Gas, Fertilizer. Add companies by editing the file.
* **GNN Lab** (`/gnn`): sector -> data -> features -> correlation graph -> 2-layer GraphSAGE (pure NumPy, CPU only, no PyTorch needed) ->
  next-month (21 trading days) forecast -> Monte Carlo with the GNN drift -> VaR / Expected Shortfall / max drawdown -> ranking, plus a
  walk-forward model comparison (GNN, GNN without edges, GBM, Random Forest, Ridge, Naive) with MAE, RMSE, MAPE and directional accuracy.
  Period selector 1Y / 3Y / 5Y / 10Y / All is a *window* on the master data; the GNN uses at most 1,500 evenly spaced training days.
* **Motion** (fade, slide, scale, count-up, graph and range animations, loading screens) is CSS/JavaScript only, respects "reduce motion" and can be
  switched off with the *Motion* button.
* Forecasts are model estimates, not guaranteed performance.

## LSTM model (temporal patterns of one stock)
**What it is.** An LSTM (Long Short-Term Memory network) is a recurrent neural network that reads a sequence day by day and keeps a memory of what it has seen.
Here it reads the last **60 trading days** of one stock and predicts its **log return over the next 21 trading days** ("next month", the same constant as the GNN),
which is converted to a predicted price, a prediction range, a risk level and a Monte Carlo cone.
**Why it fits time series.** Its gates decide what to remember and what to forget, so it can pick up trends, volatility regimes and momentum over weeks. It is also limited:
stock returns are mostly noise, so the model often cannot beat the simple "no change" forecast. The page therefore always shows the "no change" baseline next to the LSTM.
* **Inputs per day (7 features):** Open, High, Low, Close (as ln(price / last close), so they are scale-free), volume (standardised inside the window; set to 0 if the stock's volume is missing), daily log return, 20-day volatility. Built from the existing daily data in `market.db`; no separate dataset.
* **Architecture:** LSTM(32) -> dropout 0.2 -> LSTM(16) -> Dense(1); about 8,000 parameters; written in NumPy (no TensorFlow/PyTorch, no new dependency). Gradients are checked against numerical gradients in the tests.
* **Training:** chronological split 70% train / 15% validation / 15% test with an embargo of 21 days between the parts (no label information crosses a boundary); scaler fitted on training data only; Adam, gradient clipping, Huber loss, early stopping on the validation loss; at most 900 training sequences and 240 seconds.
* **Metrics (on the untouched test period):** MAE, RMSE, MAPE, directional accuracy and R-squared, next to "no change" and "historical mean" baselines.
* **Caching:** a model is trained once (`python manage.py lstm train MEBL`, or the Train button, which runs in the background, one model at a time) and saved in `data/lstm_models/` (about 70 KB per stock and horizon). Opening the page only loads it.
* **Horizons:** 5, 10 or 21 trading days (one model each). Works for any single company; no sector or graph is needed.
* **Limitations:** returns are hard to predict; test periods contain few independent months; the model sees only that stock's own history (no news, no other companies); volume and High/Low can be missing on free data. Results are model estimates, not guaranteed.

| Part | Question it answers | Looks at |
|---|---|---|
| **GNN** | how do companies of a sector move together, and what does that imply for next month? | relationships between companies (graph) |
| **LSTM** | what does the stock's own recent history suggest for next month? | temporal patterns of one stock |
| **Monte Carlo** | how wide is the range of outcomes and how risky is it? | random scenarios around an expected drift |

The GNN/LSTM comparison page shows both forecasts side by side and does not mix them into an ensemble.
Pages: `/lstm` (LSTM Lab, includes the GNN vs LSTM comparison). API: `GET /api/lstm/stocks`, `GET /api/lstm/forecast?symbol=MEBL&horizon=21`, `GET /api/lstm/metrics`, `GET /api/lstm/status`,
`POST /api/lstm/train`, `GET /api/compare/gnn-lstm?symbol=MEBL&horizon=21[&gnn_metrics=1]`.
Commands: `python manage.py lstm train MEBL FFC HBL OGDC` | `lstm train --all` | `lstm forecast MEBL` | `lstm status` | `lstm compare Banking` (caches the GNN validation for the comparison page).

## Documentation and testing
* `frontend/docs/ScenarioSim_Documentation.pdf`: complete documentation (architecture, tools, data, mathematics, interface, tests, limitations, viva Q&A). Also linked in the app (top bar).
* `TESTING.md`: step-by-step test plan. `python manage.py verify`: closed-form mathematical self-check.

## Install and run
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell (Mac/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m pytest -v                 # automated tests (GNN, LSTM, data, API)
python manage.py sync               # download 5+ years of daily history for all stocks into data/market.db
python app.py                       # open http://127.0.0.1:5000
```
`python app.py` also starts the **collector** (background thread): it syncs missing/stale daily history, backfills
today's ticks and, while the market is open (Mon-Fri 09:30-15:30 PKT), records a live tick for every stock every 30 s.

## Time frames
1m, 5m, 15m, 30m, 1h, 4h (built from recorded ticks) and 1D, 1W, 1M (from the daily history).
The forecast uses the selected time frame as its step: dt = minutes / (252 x 360) years for intraday bars, 1/252 for 1D.
**Intraday history is limited by what free sources give:** the PSX intraday feed (if it answers) backfills today's ticks,
the collector accumulates more every day it runs, and Yahoo intraday is a delayed fallback. Bars from the 30 s collector are
sampled, not every trade.

## Forecast and its validation
* GBM: `S(t+dt) = S(t)·exp[(mu − ½σ²)dt + σ√dt·Z]`; mu and sigma estimated from the last 1Y/3Y/5Y/All of daily log returns
  (intraday sigma from intraday returns when 200+ are available).
* Monte Carlo with 100 / 1,000 / 5,000 / 10,000 paths; chart shows 5-95% and 25-75% ranges and the median; scenario cards,
  probability of loss, VaR and Expected Shortfall, PDF report.
* **Backtest tab:** walk-forward test (calibrate on earlier data only) of how often the real price landed inside the predicted
  5-95% range. Use it in your project report to discuss model limits (fat tails make real coverage lower than 90%).

## Data sources and limits
* **Daily history:** Yahoo Finance (`yfinance`, `.KA`; tries `max`, 20y ... 1y because some symbols fail with `max`), then the PSX
  end-of-day feed (about 5 years, close/volume/open), then the official PSX monthly historical tables (`POST /historical`, real
  OHLC). If High/Low are missing, the recent 18 months are filled from the historical tables so candlesticks work.
* **Live price:** PSX company page, then market watch, intraday feed, Yahoo (delayed).
* **PSX portal nodes:** `dps.psx.com.pk` is served by several nodes and some answer **404 for every data route** while normal pages
  work, so a plain request is a coin flip. `services/psx_http.py` tries each node (DNS answers + known seeds), pins the one that
  works, throttles requests and stands down on 429/503. `python check_live.py MEBL` shows what each node returns.
* All sources are unofficial and may be delayed or change format. Sample CSV is artificial and always labelled SAMPLE DATA.
* Add stocks by editing `data/stocks.json` (PSX symbol + Yahoo symbol). Note: ENGRO (now ENGROH after the 2024 merger) was removed because no free history source was found for it.
* Re-running `python manage.py sync` replaces a stock's stored history with the fresh download.

## Limitations
GBM assumes constant drift and volatility, normal log-returns, no jumps, dividends, costs or liquidity effects. PSX holidays
are not modelled. Free data may be delayed; for licensed real-time data contact PSX.
