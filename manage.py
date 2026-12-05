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
    elif cmd == "verify":
        from services import verify
        text, ok = verify.report()
        print(text)
        sys.exit(0 if ok else 1)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
