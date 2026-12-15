# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Model architectures, rebuilt from model/config.json.

The two classes are copied unchanged from section 5 of notebook/training.ipynb, so
parameter names match the saved state_dict and it loads with strict=True. Which
class to build, and with which hyper-parameters, comes from config.json.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMOnly(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2, **_):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):                         # x: [B, L, F]
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)  # logit [B]


class HybridLSTMTransformer(nn.Module):
    def __init__(self, n_features, lookback, d_model=64, lstm_layers=1, n_heads=4, tf_layers=2,
                 ff_mult=2, dropout=0.2, **_):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.lstm = nn.LSTM(d_model, d_model, lstm_layers, batch_first=True)
        self.pos = nn.Parameter(torch.zeros(1, lookback, d_model))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):                         # x: [B, L, F]
        h, _ = self.lstm(self.input_proj(x))
        h = self.encoder(self.drop(h) + self.pos[:, : h.size(1)])
        h = self.norm(h)
        pooled = torch.cat([h[:, -1], h.mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)      # logit [B]


HPARAM_KEYS = ("hidden", "layers", "dropout", "d_model", "lstm_layers", "n_heads", "tf_layers", "ff_mult")


def build_model(cfg: dict) -> nn.Module:
    """Instantiate the class named in config.json with the exported hyper-parameters."""
    kw = {k: v for k, v in cfg["model_hparams"].items() if k in HPARAM_KEYS}
    if cfg["model_class"] == "LSTMOnly":
        return LSTMOnly(cfg["n_features"], **kw)
    if cfg["model_class"] == "HybridLSTMTransformer":
        return HybridLSTMTransformer(cfg["n_features"], lookback=cfg["lookback"], **kw)
    raise ValueError(f"Unknown model_class in config.json: {cfg['model_class']}")
