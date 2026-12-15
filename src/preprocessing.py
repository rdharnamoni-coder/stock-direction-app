# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Preprocessing for inference - the SAME steps as the training notebook.

Every function mirrors a cell of notebook/training.ipynb:
  clean_ohlcv      <- section 2, "cleaning"
  make_features    <- section 2, make_features()
  scale_features   <- section 3, StandardScaler fitted on training rows + clip
Every number these steps need (feature order, warm-up length, RSI period, scaler
mean/scale, clip value, lookback) is read from model/config.json, exported by the
notebook. Nothing that training decided is typed in here.

tests/test_preprocessing.py and tests/test_parity.py prove this module reproduces
the notebook's features and probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean one stock's daily bars exactly as the training notebook did."""
    df = df.drop_duplicates(subset="date", keep="first").dropna(subset=["close"]).copy()
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])          # only intraday fields missing -> use the close
    ohlc = df[["open", "high", "low", "close"]]
    df["high"], df["low"] = ohlc.max(axis=1), ohlc.min(axis=1)   # repair impossible bars
    df = df[df["close"] > 0]   # missing volume stays NaN, as in training (its features become 0)
    return df.sort_values("date").reset_index(drop=True)


def make_features(g: pd.DataFrame, warmup_days: int, rsi_period: int) -> pd.DataFrame:
    """Causal features for one stock: the value at row t uses data up to and including day t only.

    Copied from make_features() in the training notebook; the only change is that the
    warm-up length and RSI period are passed in from config.json.
    """
    g = g.sort_values("date").reset_index(drop=True)
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    logv = np.log1p(v)
    f = pd.DataFrame({"date": g["date"]})
    f["ret_1"] = np.log(c / c.shift(1))                     # close-to-close return
    f["ret_oc"] = np.log(c / o)                             # intraday return
    f["gap"] = np.log(o / c.shift(1))                       # overnight gap
    f["range_hl"] = np.log(h / l)                           # daily range
    f["upper_wick"] = (h - np.maximum(o, c)) / c
    f["lower_wick"] = (np.minimum(o, c) - l) / c
    f["vol_chg"] = logv.diff()
    f["vol_z20"] = (logv - logv.rolling(20).mean()) / logv.rolling(20).std()
    f["ret_5"] = np.log(c / c.shift(5))
    f["ret_20"] = np.log(c / c.shift(20))
    f["volat_20"] = f["ret_1"].rolling(20).std()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    f["rsi_14"] = (100 - 100 / (1 + gain / (loss + 1e-12))) / 100 - 0.5
    f["ma_ratio_20"] = c / c.rolling(20).mean() - 1
    f["close"] = c.to_numpy()                               # for display and back-testing only
    nxt = c.shift(-1)
    f["target"] = np.where(nxt.isna(), np.nan, (nxt > c).astype(float))
    return f.iloc[warmup_days:].reset_index(drop=True)      # drop rolling warm-up rows


def scale_features(feat: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Standardise with the TRAINING scaler statistics from config.json, then clip."""
    X = feat[cfg["features"]].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float64)
    Z = (X - np.asarray(cfg["scaler_mean"], dtype=np.float64)) / np.asarray(cfg["scaler_scale"], dtype=np.float64)
    return np.clip(Z, -cfg["clip_value"], cfg["clip_value"]).astype(np.float32)


def min_rows_needed(cfg: dict) -> int:
    """Raw daily rows needed for one prediction: the warm-up plus one full window."""
    return int(cfg["warmup_days"]) + int(cfg["lookback"])


def build_windows(Z: np.ndarray, lookback: int) -> np.ndarray:
    """All complete windows [N, lookback, F]; window i ends at row i + lookback - 1."""
    n = len(Z) - lookback + 1
    if n <= 0:
        return np.empty((0, lookback, Z.shape[1]), dtype=np.float32)
    idx = np.arange(lookback)[None, :] + np.arange(n)[:, None]
    return Z[idx]


def prepare(df_clean: pd.DataFrame, cfg: dict):
    """Clean bars -> (feature table, scaled matrix, all windows). Raises ValueError if too short."""
    feat = make_features(df_clean, cfg["warmup_days"], cfg["rsi_period"])
    if len(feat) < cfg["lookback"]:
        raise ValueError("not enough rows after the warm-up period")
    Z = scale_features(feat, cfg)
    return feat, Z, build_windows(Z, cfg["lookback"])
