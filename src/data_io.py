# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Reading and validating an uploaded price file.

Accepts one stock's daily price history as CSV in the common free formats:
  * Kaggle S&P 500 (date, open, high, low, close, volume, Name)
  * Yahoo Finance  (Date, Open, High, Low, Close, Adj Close, Volume)
  * Nasdaq.com     (Date, Close/Last, Volume, Open, High, Low) with "$" prices, newest first
  * Stooq          (Date, Open, High, Low, Close, Volume)
Every problem is raised as InputError with a message the user can act on, so the
web app shows a message instead of crashing.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".txt"}
MAX_ROWS = 5000

ALIASES = {
    "date": ["date", "datetime", "timestamp", "time", "day"],
    "open": ["open", "open price"],
    "high": ["high", "high price"],
    "low": ["low", "low price"],
    "close": ["close", "close/last", "close price", "last", "price"],
    "volume": ["volume", "vol", "vol.", "shares traded"],
}
TICKER_COLS = ["name", "ticker", "symbol"]


class InputError(ValueError):
    """A problem with the user's file, with a message that is safe to show them."""


def check_extension(filename: str) -> None:
    if not filename:
        raise InputError("No file was selected. Choose a .csv file with daily prices.")
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise InputError(f"'{filename}' is not a CSV file. Upload a .csv file of daily prices "
                         f"(for example, downloaded from Yahoo Finance or Nasdaq.com).")


def _to_number(s: pd.Series) -> pd.Series:
    """Numbers as written by finance sites: '$1,234.50', '1.2M' volumes, 'null'."""
    if s.dtype.kind in "if":
        return s.astype(float)
    cleaned = s.astype(str).str.replace(r"[\$,£€\s]", "", regex=True).str.upper()
    mult = cleaned.str[-1].map({"K": 1e3, "M": 1e6, "B": 1e9}).fillna(1.0)
    cleaned = cleaned.where(~cleaned.str[-1].isin(["K", "M", "B"]), cleaned.str[:-1])
    return pd.to_numeric(cleaned, errors="coerce") * mult


def read_price_csv(raw: bytes, min_rows: int) -> tuple[pd.DataFrame, dict]:
    """Bytes of an uploaded file -> (DataFrame[date, open, high, low, close, volume], info dict)."""
    if raw is None or len(raw.strip()) == 0:
        raise InputError("The file is empty.")
    if b"\x00" in raw[:2048]:
        raise InputError("This looks like a binary file (for example an image or Excel file), not a CSV text file.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")   # sniffs , or ;
    except Exception:
        raise InputError("The file could not be parsed as CSV. Check that it has a header row and comma-separated columns.")
    if df.empty:
        raise InputError("The file has a header but no data rows.")

    # ---- map column names ---------------------------------------------------------
    norm = {c: re.sub(r"\s+", " ", str(c).strip().lower()) for c in df.columns}
    found = {}
    for target, names in ALIASES.items():
        for col, n in norm.items():
            if n in names and target not in found:
                found[target] = col
    missing = [k for k in ALIASES if k not in found]
    if missing:
        cols = ", ".join(map(str, df.columns))[:120]
        raise InputError(f"Missing column(s): {', '.join(missing)}. The file needs Date, Open, High, Low, Close and "
                         f"Volume columns. Columns found: {cols}.")

    ticker = None
    for col, n in norm.items():
        if n in TICKER_COLS:
            vals = df[col].dropna().astype(str).unique()
            if len(vals) > 1:
                raise InputError(f"The file contains {len(vals)} different stocks ({', '.join(vals[:5])}"
                                 f"{'...' if len(vals) > 5 else ''}). Upload one stock per file.")
            ticker = vals[0] if len(vals) else None

    out = pd.DataFrame({"date": pd.to_datetime(df[found["date"]], errors="coerce", format="mixed")})
    for k in ["open", "high", "low", "close", "volume"]:
        out[k] = _to_number(df[found[k]])

    n_bad_dates = int(out["date"].isna().sum())
    if n_bad_dates > 0.1 * len(out):
        raise InputError(f"{n_bad_dates} of {len(out)} dates could not be read. Use a standard date format such as 2026-12-11.")
    out = out.dropna(subset=["date"])
    if out["close"].notna().sum() == 0:
        raise InputError("The Close column contains no numbers.")
    if (out["close"].dropna() <= 0).all():
        raise InputError("All closing prices are zero or negative.")
    if out["volume"].notna().sum() == 0:
        raise InputError("The Volume column contains no numbers.")
    if out[["open", "high", "low", "close"]].isna().all(axis=1).mean() > 0.2:
        raise InputError("More than 20% of rows have no prices at all.")

    out = out.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if len(out) >= 3:
        gap = out["date"].diff().dt.days.median()
        if gap > 4:
            raise InputError(f"The rows are about {gap:.0f} days apart. The model needs DAILY prices, "
                             f"not weekly or monthly data.")
    truncated = len(out) > MAX_ROWS
    if truncated:
        out = out.iloc[-MAX_ROWS:].reset_index(drop=True)
    if len(out) < min_rows:
        raise InputError(f"The file has {len(out)} trading days, but the model needs at least {min_rows} "
                         f"(the rolling features need a warm-up period before the model's input window). "
                         f"Download about 3 months or more of daily prices.")

    info = {
        "ticker": ticker,
        "rows": len(out),
        "first_date": out["date"].iloc[0].date().isoformat(),
        "last_date": out["date"].iloc[-1].date().isoformat(),
        "rows_with_missing_values": int(out[["open", "high", "low", "close", "volume"]].isna().any(axis=1).sum()),
        "dropped_bad_dates": n_bad_dates,
        "truncated_to_last": MAX_ROWS if truncated else None,
    }
    return out, info
