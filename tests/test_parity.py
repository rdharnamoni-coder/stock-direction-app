# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Parity: the same three inputs give the same probabilities in the notebook and in the app.

tests/fixtures/parity/ is written by notebook/m3_export_for_app.ipynb: three raw price files
(straight from the Kaggle data) and the P(UP) the training pipeline produced for each. Here
they go through the app's OWN path: CSV reader -> cleaning -> features -> scaler -> model.
"""
import json

import pytest

from tests.conftest import FIXTURES, MODEL_DIR, needs_model

EXPECTED = FIXTURES / "parity" / "parity_expected.json"
CASES = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else []
TOLERANCE = 1e-3          # the brief asks for 2-3 decimal places; we require 3


@pytest.fixture(scope="module")
def predictor():
    from src.inference import Predictor
    return Predictor(MODEL_DIR)


@needs_model
def test_weights_match_config(predictor):
    """Loading uses strict=True, so any disagreement between config.json and the weights fails here."""
    assert predictor.n_params > 0 and len(predictor.classes) == 2


@needs_model
@pytest.mark.skipif(not CASES, reason="run notebook/m3_export_for_app.ipynb and unzip m3_export.zip first")
@pytest.mark.parametrize("case", CASES, ids=[c["file"] for c in CASES])
def test_parity_with_notebook(predictor, case):
    from src.data_io import read_price_csv
    prices, _ = read_price_csv((FIXTURES / "parity" / case["file"]).read_bytes(), predictor.min_rows)
    r = predictor.predict(prices, with_backtest=False)
    assert r["last_date"] == case["last_input_date"]
    assert abs(r["p_up"] - case["prob_up_notebook"]) < TOLERANCE, \
        f"app {r['p_up']:.6f} vs notebook {case['prob_up_notebook']:.6f}"
