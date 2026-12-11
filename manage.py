"""Command line tools.

    python manage.py sync            # download 5+ years of daily history for every stock into data/market.db
    python manage.py sync MEBL FFC   # only these tickers
    python manage.py ticks           # backfill today's intraday ticks from the PSX intraday feed
    python manage.py sync --sector Banking   # only one sector (history is MERGED into the master data, never replaced)
    python manage.py audit           # earliest/latest date, rows, missing days, duplicates, columns per company
    python manage.py import-db OLD\\data\\market.db   # merge an older database (e.g. from a previous project folder) into this one
    python manage.py status          # what is stored in the database
    python manage.py verify          # check the maths: simulation vs closed-form GBM formulas
    python manage.py gnn Banking     # sector GNN forecast table in the terminal (needs stored history)
    python manage.py lstm train MEBL FFC [--horizon 21] [--epochs 30]   # train + save LSTM models (data/lstm_models/); --all = every stock with enough data
    python manage.py lstm status | forecast MEBL [--horizon 21] | compare Banking   # list models / terminal forecast / cache GNN validation for the comparison page
"""
import sys

from services import data_loader, db, ingest
from services.data_cleaning import DataError


def tickers(args):
    known = [s["ticker"] for s in data_loader.list_stocks()]
    sel = [a.upper() for a in args] or known
    for t in sel:
        if t not in known:
            print(f"[SKIP] {t}: not listed in data/stocks.json")
    return [t for t in sel if t in known]


def main(argv):
    cmd, args = (argv[0] if argv else "status"), argv[1:]
    if "--sector" in args:                                   # expand a sector name into its tickers
        i = args.index("--sector"); sec = args[i + 1] if i + 1 < len(args) else ""
        names = [s["ticker"] for s in data_loader.list_stocks() if s.get("sector", "").lower() == sec.lower()]
        if not names:
            print(f"Unknown sector '{sec}'. Sectors: {sorted({s.get('sector') for s in data_loader.list_stocks()})}"); return
        args = args[:i] + names + args[i + 2:]
    if cmd == "sync":
        for t in tickers(args):
            try:
                r = ingest.sync_daily(t, force=True)
                flag = "OK   " if r["years"] >= ingest.MIN_YEARS else "SHORT"
                print(f"[{flag}] {t}: {r['rows']} rows ({r['added']:+d} new), {r['first']} -> {r['last']}, {r['years']} years | {r['source']}")
                if r["years"] < ingest.MIN_YEARS:
                    print("        less than 5 years from the free sources; upload a longer CSV if you need more.")
            except DataError as e:
                print(f"[FAIL] {t}: {e}")
    elif cmd == "ticks":
        for t in tickers(args):
            try:
                print(f"[OK]   {t}: {ingest.backfill_ticks(t)} new ticks stored")
            except Exception as e:
                print(f"[FAIL] {t}: {str(e)[:150]}")
    elif cmd == "status":
        print(f"database: {db.DB_PATH}")
        for r in db.status([s["ticker"] for s in data_loader.list_stocks()]):
            print(f"  {r['symbol']:6} daily={r['daily_rows']:5} years={r['years']:5} {r['first']} -> {r['last']}  ticks={r['ticks']}")
    elif cmd == "gnn":
        from gnn.forecast import run_forecast
        from services import sectors
        sector = args[0] if args else "Banking"
        r = run_forecast([m["ticker"] for m in sectors.members(sector)], n_sims=1000)
        print(f"{sector}: GNN next-month forecast (model estimate, not guaranteed)  origin {r['training']['origin_date']}")
        for c in sorted(r["companies"], key=lambda c: c["rank"]["overall"]):
            print(f"  #{c['rank']['overall']:<4} {c['symbol']:6} price {c['price']:9.2f} -> {c['expected_price']:9.2f} ({c['expected_return_pct']:+.2f}%)  "
                  f"range {c['interval']['low']:.2f}-{c['interval']['high']:.2f}  P(loss) {c['risk']['prob_loss']:.1f}%  risk {c['risk_level']}")
        for w in r["warnings"]:
            print("  warning:", w)
    elif cmd == "audit":
        from services import data_audit
        print(data_audit.audit_text(data_audit.audit()))
    elif cmd == "import-db":
        from services import data_audit
        if not args:
            print("usage: python manage.py import-db PATH_TO_OLD_market.db"); return
        r = data_audit.import_db(args[0])
        for c in r["companies"]:
            print(f"[{'OK  ' if c['applied'] else 'SKIP'}] {c['symbol']}: {c['rows_before']} -> {c['rows_after']} rows ({c['added']:+d}) {c['first_after']} -> {c['last_after']}" + (f"  ({c['reason']})" if c['reason'] else ""))
        print(f"ticks added: {r['ticks_added']}")
    elif cmd == "lstm":
        from lstm import forecast as LF
        sub, rest = (args[0] if args else "status"), args[1:]
        def opt(name, default):
            if name in rest:
                i = rest.index(name); v = rest[i + 1]; del rest[i:i + 2]; return type(default)(v)
            return default
        horizon, epochs = opt("--horizon", 21), opt("--epochs", 30)
        if sub == "train":
            syms = [t for t in tickers([] if "--all" in rest else rest)]
            for t in syms:
                try:
                    m = LF.train(t, horizon, epochs=epochs, progress=lambda e, n, a, b: print(f"  {t} epoch {e}/{n} train {a:.4f} val {b if b is None else round(b, 4)}", end="\r"))
                    x = m["metrics"]["lstm"]; nv = m["metrics"]["naive_no_change"]
                    print(f"[OK]   {t} h={horizon}: {m['epochs_run']} epochs ({m['seconds']} s), test MAPE {x['mape']:.2f}% (naive {nv['mape']:.2f}%), directional accuracy {x['directional_accuracy']:.1f}%, R2 {x['r2']:.3f}   ")
                except DataError as e:
                    print(f"[SKIP] {t}: {e}")
        elif sub == "forecast":
            for t in tickers(rest):
                try:
                    f = LF.forecast(t, horizon)
                    print(f"{t}: {f['current_price']:.2f} -> {f['predicted_price']:.2f} ({f['expected_return_pct']:+.2f}%) range {f['interval']['low']:.2f}-{f['interval']['high']:.2f}, risk {f['risk_level']}  [model estimate, not guaranteed]")
                except DataError as e:
                    print(f"[FAIL] {t}: {e}")
        elif sub == "compare":
            from lstm.compare import gnn_validation
            sec = " ".join(rest) or "Banking"; g = gnn_validation(sec, compute=True); print(f"GNN validation cached for {sec}: " + ", ".join(f"{m['name']} MAPE {m['mape']:.2f}%" for m in g["models"][:3]))
        else:
            for m in LF.list_models():
                print(f"  {m['symbol']:6} h={m['horizon_days']:>2}  trained {m['trained_at']}  data to {m['data_last']}  MAPE {m['mape']:.2f}%  directional {m['directional_accuracy']:.1f}%")
            print("(no models yet: python manage.py lstm train --all)" if not LF.list_models() else "")
    elif cmd == "verify":
        from services import verify
        text, ok = verify.report()
        print(text)
        sys.exit(0 if ok else 1)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
