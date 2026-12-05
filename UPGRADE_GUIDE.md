# Upgrade guide (keep your 18+ years of data)

Your history lives in `data\market.db` of the project folder where you ran `python manage.py sync`. A new zip contains **no database**, so nothing of yours is overwritten.
Pick ONE option.

## Option A: extract over your current folder (simplest)
Close `python app.py`, then in PowerShell (change the paths to your current folder):
```powershell
deactivate
Expand-Archive "$env:USERPROFILE\Downloads\spss-flask-v10.zip" -DestinationPath "$env:TEMP\spss10" -Force
Copy-Item "$env:TEMP\spss10\stock-price-scenario-simulator\*" -Destination "$HOME\Desktop\spss-v8\stock-price-scenario-simulator" -Recurse -Force
cd "$HOME\Desktop\spss-v8\stock-price-scenario-simulator"
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
`data\market.db` is not in the zip, so it stays as it is.

## Option B: new folder + import
```powershell
Expand-Archive "$env:USERPROFILE\Downloads\spss-flask-v10.zip" -DestinationPath .\spss-v10
cd spss-v10\stock-price-scenario-simulator
python -m venv .venv ; .venv\Scripts\Activate.ps1 ; python -m pip install -r requirements.txt
python manage.py import-db ..\..\spss-v8\stock-price-scenario-simulator\data\market.db
```

## Then check that nothing was lost
```powershell
python manage.py audit                 # every company: first date, last date, rows, gaps, duplicates (expect about 18.9 years for your 7 companies)
python manage.py sync --sector Banking # adds the new banks and MERGES newer rows; existing history is kept
python manage.py audit                 # rows never decrease
python -m pytest -v
python app.py                          # open http://127.0.0.1:5000/gnn
```
A backup of the database is written to `data\backups\` before each update.
