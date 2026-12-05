"""Kept for convenience: same as `python manage.py sync [TICKERS]`."""
import sys

import manage

manage.main(["sync"] + sys.argv[1:])
