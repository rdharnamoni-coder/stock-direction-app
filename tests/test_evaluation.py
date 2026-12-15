# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
import numpy as np
import pytest

from src.evaluation import backtest, calibration_lookup, confidence_label, roc_auc, wilson_interval


def test_auc_known_values():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert roc_auc([1, 1], [0.3, 0.6]) is None


def test_auc_matches_sklearn_if_installed():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), np.round(rng.random(500), 2)     # rounding creates ties
    assert roc_auc(y, p) == pytest.approx(sk.roc_auc_score(y, p))


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(52, 100)
    assert lo < 0.52 < hi and lo > 0.4 and hi < 0.65


def test_backtest_and_baselines():
    y = np.array([1, 0, 1, 1])
    r = backtest(y, np.array([0.6, 0.4, 0.6, 0.4]), ret_1=np.array([-0.01, 0.02, -0.01, 0.01]), threshold=0.5)
    assert r["n"] == 4 and r["model_acc"] == 0.75 and r["always_up_acc"] == 0.75 and r["reversal_acc"] == 0.75


def test_confidence_labels():
    assert confidence_label(0.505)[0] == "very low"
    assert confidence_label(0.48)[0] == "low"
    assert confidence_label(0.56)[0] == "moderate"
    assert confidence_label(0.9)[0] == "unusually high"


def test_calibration_lookup():
    cal = {"bins": [{"margin_low": 0, "margin_high": 0.02, "n": 10, "accuracy": 0.5},
                    {"margin_low": 0.02, "margin_high": 0.5, "n": 0, "accuracy": None}]}
    assert calibration_lookup(0.51, cal)["accuracy"] == 0.5
    assert calibration_lookup(0.8, cal) is None
    assert calibration_lookup(0.5, None) is None
