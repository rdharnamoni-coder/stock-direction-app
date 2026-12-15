# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Pure-NumPy helpers for honest reporting: metrics, intervals and confidence wording.

No PyTorch here, so these functions are unit-tested without the model.
"""
from __future__ import annotations

import math

import numpy as np


def roc_auc(y, p) -> float | None:
    """ROC-AUC via the Mann-Whitney U statistic (ties get half credit). None if only one class."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(p):                                      # average ranks over ties
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; stays sensible for small n."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = correct / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def backtest(y, p, ret_1, threshold: float) -> dict:
    """Score the model on every day of an uploaded history whose next-day outcome is known.

    Compared with the notebook's naive baselines: always-UP and the short-term
    reversal rule (UP if today's return <= 0).
    """
    y = np.asarray(y).astype(int)
    n = len(y)
    if n == 0:
        return {"n": 0}
    pred = (np.asarray(p) >= threshold).astype(int)
    rev = (np.asarray(ret_1) <= 0).astype(int)
    k_model, k_up, k_rev = int((pred == y).sum()), int((y == 1).sum()), int((rev == y).sum())
    lo, hi = wilson_interval(k_model, n)
    return {
        "n": n,
        "model_acc": k_model / n,
        "model_acc_ci": (lo, hi),
        "model_auc": roc_auc(y, p),
        "always_up_acc": k_up / n,
        "reversal_acc": k_rev / n,
        "beats_reversal": k_model > k_rev,
        "beats_always_up": k_model > k_up,
        "ci_includes_coin_flip": lo <= 0.5 <= hi,
    }


def confidence_label(p_up: float) -> tuple[str, str]:
    """Plain-language strength of a probability, measured as distance from 50%."""
    m = abs(p_up - 0.5)
    if m < 0.01:
        return "very low", "This is essentially a coin flip."
    if m < 0.03:
        return "low", "The model leans slightly one way, but the signal is weak."
    if m < 0.08:
        return "moderate", "Stronger than usual for this model, but still far from certain."
    return "unusually high", "Rare for this model. Treat with suspicion: unusual inputs can produce overconfident outputs."


def calibration_lookup(p_up: float, calibration: dict | None) -> dict | None:
    """How often the model was right on VALIDATION data when it was about this confident."""
    if not calibration or "bins" not in calibration:
        return None
    m = abs(p_up - 0.5)
    for b in calibration["bins"]:
        if b["margin_low"] <= m < b["margin_high"] or (b["margin_high"] >= 0.5 and m >= b["margin_low"]):
            return b if b.get("n", 0) > 0 else None
    return None
