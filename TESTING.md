# How to test ScenarioSim (step by step)

Do the steps in order. Run each command separately and read the result before the next step.
Commands are for Windows PowerShell inside the project folder (the one that contains `app.py`).

## 0. Setup (once)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Expected: the prompt starts with `(.venv)` and the install ends without errors.

## 1. Automated tests (about 20 seconds, no internet needed)
```powershell
python -m pytest -v
```
Expected: `69 passed` (the number may grow in later versions) and no `FAILED`.

## 2. Mathematical self-check
```powershell
python manage.py verify
```
Expected: every line `[PASS]` and `16 of 16 checks passed`. This compares the simulation with exact GBM formulas
(mean, median, variance, percentiles, probability of loss, VaR, Expected Shortfall, estimators, backtest coverage).

## 3. Data
```powershell
python check_live.py MEBL          # which sources work on your computer
python manage.py sync              # download 5+ years of daily history for every stock
python manage.py status            # what is stored
```
Expected: `status` shows about 18-19 years and several thousand daily rows for each stock. Note: PSX data routes may answer 404/503; Yahoo
and the company page should still work. Send the output of `check_live.py` if something is `[FAIL]`.

## 4. Start the app
```powershell
python app.py
```
Open http://127.0.0.1:5000 . Keep the terminal open (it also runs the collector that records live ticks).

## 5. Dashboard checklist
| # | Action | Expected result |
|---|--------|-----------------|
| 1 | Look at the market-watch table | 7 stocks with price, trend line and change %. Prices differ from the PSX website by at most a short delay. |
| 2 | Click each stock | Symbol bar, chart and forecast sentence update; History shows about 18+ years. |
| 3 | Time frame 1D, then 1W, 1M | Candles change; no error message. |
| 4 | Candles / Line, SMA 20/50, Volume toggles | Chart redraws correctly. |
| 5 | Run forecast twice with seed `42` | Identical numbers both times (seed is shown under the button). |
| 6 | Change horizon (5, 21, 63, 252), simulations (100 ... 10,000), window (1Y ... All) | Amber range widens with the horizon; 10,000 simulations give a smoother, steadier range. |
| 7 | Tabs Forecast / Risk / Statistics / Data | Scenario cards, histogram, probability of loss gauge, VaR and ES, statistics, database table. |
| 8 | PDF report | A PDF downloads; its numbers equal the screen (same seed). |
| 9 | Backtest tab: horizon 21, calibrate on 3Y, Run | Coverage of the 90% range (target about 90%, a single run varies by about 2 points) for each stock; note the values. |
| 10 | Upload a correct CSV | Accepted; cleaning summary appears. |
| 11 | Upload a wrong file (missing column), a .txt file, a file over 2 MB | Clear error messages; the app keeps working. |
| 12 | Theme button | Light and dark both readable. |

## 6. Intraday (1m, 5m, 15m, 30m, 1h, 4h)
**When the market is closed (evenings, weekends):** choose a time frame such as 5m on a PSX stock. You will see a message with the number of
stored ticks and the next market open, and a button **Preview intraday with SAMPLE DATA**. Click it: SAMPLE (artificial) intraday candles
and an intraday forecast appear. Check every time frame 1m ... 4h and the forecast sentence. These data are synthetic and labelled.

**When the market is open (Monday-Friday 09:30-15:30 PKT):** keep `python app.py` running. Every 30 seconds one live tick per stock is stored.
After a few minutes the 1m/5m charts of a PSX stock show real recorded bars (sampled every 30 s). Check: the last bar moves with the live
price, the forecast starts from the last bar, nights and weekends are hidden.

## 7. Error and edge cases
- Stop internet: the app should still start and show stored history; live prices show `n/a`.
- Ask for a horizon of 0 or above the maximum: a clear message, no crash.
- Select a stock with no stored history: message that tells you to run `python manage.py sync SYMBOL` or upload a CSV.

## 8. Record your results
| Stock | Years of history | Backtest coverage (21 d, 3Y) | Forecast 5-95% range (63 d) | Notes |
|-------|------------------|------------------------------|-----------------------------|-------|
| MEBL | | | | |
| FFC | | | | |
| LUCK | | | | |
| OGDC | | | | |
| HBL | | | | |
| UBL | | | | |
| PPL | | | | |

## Troubleshooting
- `cd` fails: you are in the wrong folder; run `dir` and look for `app.py`.
- Port busy: close the old terminal running `python app.py` (Ctrl+C) and start again.
- Charts empty: open the browser console (F12) and send the error text.
- Live prices `n/a`: run `python check_live.py MEBL` and send the output.


## 9. v10 checks: data preservation, GNN Lab, animations
1. `python manage.py audit` before and after `python manage.py sync`: first date and rows of each company must not get worse (rows only grow). A copy appears in `data\backups\`.
2. Open http://127.0.0.1:5000/gnn : choose **Banking**; the market overview shows 10 cards. Companies without stored data show a red card and the command to fix it
   (`python manage.py sync --sector Banking`).
3. Press **Run GNN forecast**: overlay "Fetching PSX Market Data...", "Training GNN Model...", then "Running N scenarios...". Check the graph (hover a node: neighbours and
   correlations highlight), the forecast table (expected price, return, range, risk level, probability of loss), the Monte Carlo chart (company tabs), risk table and ranking.
4. Change the **period** (1Y ... All) and **threshold** (0.5 / 0.6 / 0.7): graph and statistics update; the stored data does not change (`audit` again).
5. **Model comparison -> Run walk-forward backtest**: MAE, RMSE, MAPE, directional accuracy for each model, fold dates, leakage controls. Do not expect the GNN to always win; compare with "Naive (no change)".
6. **Motion** button: switch off; everything still works. Windows "reduce motion" is respected.
7. Terminal page: the new period selector (1Y/3Y/5Y/10Y/All) changes the chart range, the statistics and the forecast parameters.


## 10. LSTM checks
1. `python -m pytest -q` : all tests pass (the LSTM tests train tiny models on temporary data and never touch your real database or models).
2. `python manage.py lstm train MEBL FFC HBL OGDC` : prints test MAPE next to the "no change" MAPE, directional accuracy and R-squared for each stock. Do not expect the LSTM to always beat "no change".
3. `python manage.py lstm forecast MEBL FFC HBL OGDC` and `python manage.py lstm status`.
4. Open `/lstm` : pick a stock; if it is not trained the page says so; press **Train / retrain model** and watch the progress bar; then **Run LSTM forecast**.
5. **Compare for this stock** shows GNN and LSTM side by side; **Compare + compute GNN validation** adds the GNN's walk-forward numbers (slower, cached afterwards).
6. GNN still works: `python manage.py verify`, `python manage.py gnn Banking`, `python manage.py gnn "Oil & Gas"`, and the `/gnn` page.
