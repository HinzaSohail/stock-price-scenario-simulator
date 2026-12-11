import os
import tempfile

os.environ.setdefault("SPSS_DB", os.path.join(tempfile.mkdtemp(), "test_market.db"))   # tests never touch the real DB
os.environ.setdefault("SPSS_LSTM_DIR", os.path.join(tempfile.mkdtemp(), "lstm_models"))  # ... nor the real trained LSTM models
