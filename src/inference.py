# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Inference: load the exported artefacts ONCE, then predict() on one stock's prices.

Artefacts (all written by the notebooks, never edited by hand):
  model/best_model.pth           state_dict of the selected model (training.ipynb, section 9)
  model/config.json              architecture + every preprocessing parameter (training.ipynb, section 9)
  model/classes.json             label names in the model's own order; index 1 = positive class
  model/validation_summary.json  validation metrics + calibration bins (m3_export_for_app.ipynb)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import preprocessing as pp
from .evaluation import backtest, calibration_lookup, confidence_label
from .model import build_model


class Predictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text())
        self.classes = json.loads((self.model_dir / "classes.json").read_text())
        summary = self.model_dir / "validation_summary.json"
        self.validation = json.loads(summary.read_text()) if summary.exists() else None

        self.model = build_model(self.cfg)
        state = torch.load(self.model_dir / "best_model.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)   # any mismatch with config.json fails loudly
        self.model.eval()                                # dropout off -> deterministic output
        self.threshold = float(self.cfg.get("threshold", 0.5))
        self.lookback = int(self.cfg["lookback"])
        self.min_rows = pp.min_rows_needed(self.cfg)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict_proba_windows(self, windows: np.ndarray, batch: int = 1024) -> np.ndarray:
        """P(UP) for windows [N, lookback, F] (float32, already scaled)."""
        out = []
        for i in range(0, len(windows), batch):
            logits = self.model(torch.from_numpy(np.ascontiguousarray(windows[i:i + batch])))
            out.append(torch.sigmoid(logits).numpy())
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def predict(self, prices: pd.DataFrame, with_backtest: bool = True) -> dict:
        """prices: one stock's daily bars with columns date, open, high, low, close, volume."""
        t0 = time.perf_counter()
        clean = pp.clean_ohlcv(prices)
        t1 = time.perf_counter()
        feat = pp.make_features(clean, self.cfg["warmup_days"], self.cfg["rsi_period"])
        if len(feat) < self.lookback:
            raise ValueError("not enough rows left after cleaning and the warm-up period")
        t2 = time.perf_counter()
        Z = pp.scale_features(feat, self.cfg)
        windows = pp.build_windows(Z, self.lookback)
        t3 = time.perf_counter()
        p_last = float(self.predict_proba_windows(windows[-1:])[0])     # the prediction the user sees
        t4 = time.perf_counter()

        label = self.classes[int(p_last >= self.threshold)]
        strength, explanation = confidence_label(p_last)
        last_window = windows[-1]
        result = {
            "label": label,
            "p_up": p_last,
            "threshold": self.threshold,
            "confidence": strength,
            "confidence_text": explanation,
            "calibration": calibration_lookup(p_last, self.validation),
            "last_date": pd.Timestamp(feat["date"].iloc[-1]).date().isoformat(),
            "window_start": pd.Timestamp(feat["date"].iloc[-self.lookback]).date().isoformat(),
            "last_close": float(feat["close"].iloc[-1]),
            "extreme_share": float((np.abs(last_window) > 3).mean()),
            "timings_ms": {"clean": (t1 - t0) * 1e3, "features": (t2 - t1) * 1e3,
                           "scale_window": (t3 - t2) * 1e3, "forward": (t4 - t3) * 1e3},
            "window": last_window,                       # [lookback, F] scaled input, for the heat-map
            "closes": feat[["date", "close"]].tail(120),
        }
        if with_backtest:
            # every earlier window whose next-day outcome is already in the file
            y = feat["target"].to_numpy()[self.lookback - 1:]
            known = ~np.isnan(y)
            if known.sum() > 0:
                p_all = self.predict_proba_windows(windows[known])
                ret1 = feat["ret_1"].to_numpy()[self.lookback - 1:][known]
                result["backtest"] = backtest(y[known], p_all, ret1, self.threshold)
                result["backtest"]["first_date"] = pd.Timestamp(feat["date"].iloc[self.lookback - 1]).date().isoformat()
        result["inference_ms"] = result["timings_ms"]["forward"]
        result["total_ms"] = (time.perf_counter() - t0) * 1e3
        return result
