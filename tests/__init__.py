import os
import tempfile

os.environ.setdefault("SPSS_DB", os.path.join(tempfile.mkdtemp(), "test_market.db"))   # tests never touch the real DB
