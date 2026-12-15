# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""The app's preprocessing must match training and must never look into the future."""
import numpy as np
import pandas as pd

from src import preprocessing as pp
from tests.conftest import synthetic_prices


def test_feature_order_and_count(prices, cfg):
    feat = pp.make_features(prices, cfg["warmup_days"], cfg["rsi_period"])
    assert all(c in feat.columns for c in cfg["features"])
    Z = pp.scale_features(feat, cfg)
    assert Z.shape == (len(prices) - cfg["warmup_days"], cfg["n_features"])
    assert Z.dtype == np.float32


def test_no_lookahead(cfg):
    """Changing prices AFTER day t must not change the features of day t."""
    a = synthetic_prices(150, seed=1)
    b = a.copy()
    b.loc[100:, ["open", "high", "low", "close"]] *= 1.5
    b.loc[100:, "volume"] *= 3
    fa = pp.make_features(a, cfg["warmup_days"], cfg["rsi_period"])
    fb = pp.make_features(b, cfg["warmup_days"], cfg["rsi_period"])
    t = 100 - cfg["warmup_days"] - 1                       # feature row of the last unchanged day
    pd.testing.assert_frame_equal(fa[cfg["features"]].iloc[: t + 1], fb[cfg["features"]].iloc[: t + 1])


def test_short_slice_gives_same_window_as_full_history(cfg):
    """Core of the parity design: warm-up + lookback rows reproduce the full-history features."""
    full = synthetic_prices(400, seed=2)
    n = pp.min_rows_needed(cfg)
    _, _, w_full = pp.prepare(pp.clean_ohlcv(full), cfg)
    _, _, w_slice = pp.prepare(pp.clean_ohlcv(full.tail(n)), cfg)
    np.testing.assert_allclose(w_full[-1], w_slice[-1], rtol=0, atol=1e-6)


def test_scaling_uses_config_statistics(prices, cfg):
    feat = pp.make_features(prices, cfg["warmup_days"], cfg["rsi_period"])
    X = feat[cfg["features"]].to_numpy()
    expected = np.clip((X - np.array(cfg["scaler_mean"])) / np.array(cfg["scaler_scale"]),
                       -cfg["clip_value"], cfg["clip_value"])
    np.testing.assert_allclose(pp.scale_features(feat, cfg), expected, rtol=1e-6, atol=1e-6)


def test_cleaning_matches_training_rules():
    df = synthetic_prices(60, seed=3)
    df.loc[5, "open"] = np.nan                     # missing intraday value -> filled with close
    df.loc[6, "high"] = df.loc[6, "low"] * 0.9     # impossible bar -> repaired
    df = pd.concat([df, df.iloc[[10]]])            # duplicated day -> dropped
    out = pp.clean_ohlcv(df)
    assert len(out) == 60
    assert out.loc[5, "open"] == out.loc[5, "close"]
    assert (out["high"] >= out[["open", "close", "low"]].max(axis=1)).all()
    assert (out["low"] <= out[["open", "close", "high"]].min(axis=1)).all()


def test_windows_shape(cfg):
    Z = np.zeros((70, cfg["n_features"]), dtype=np.float32)
    W = pp.build_windows(Z, cfg["lookback"])
    assert W.shape == (70 - cfg["lookback"] + 1, cfg["lookback"], cfg["n_features"])
