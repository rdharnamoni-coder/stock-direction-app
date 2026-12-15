# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "model"
FIXTURES = ROOT / "tests" / "fixtures"
HAVE_MODEL = (MODEL_DIR / "best_model.pth").exists() and (MODEL_DIR / "config.json").exists()

needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="model/best_model.pth not present - copy the exported artefacts first")


def synthetic_prices(n=120, seed=0, start="2025-01-02"):
    """A plausible random-walk daily price history (for tests that need any valid input)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    vol = rng.integers(1_000_000, 9_000_000, n).astype(float)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})


@pytest.fixture
def prices():
    return synthetic_prices()


@pytest.fixture
def cfg():
    """The real config.json if present, else a stand-in with the same keys (for model-free tests)."""
    path = MODEL_DIR / "config.json"
    if path.exists():
        return json.loads(path.read_text())
    feats = ["ret_1", "ret_oc", "gap", "range_hl", "upper_wick", "lower_wick", "vol_chg", "vol_z20",
             "ret_5", "ret_20", "volat_20", "rsi_14", "ma_ratio_20"]
    return {"features": feats, "n_features": 13, "lookback": 30, "warmup_days": 20, "rsi_period": 14,
            "scaler_mean": [0.0] * 13, "scaler_scale": [1.0] * 13, "clip_value": 5.0, "threshold": 0.5}
