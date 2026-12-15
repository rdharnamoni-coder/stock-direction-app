# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Download the unseen test inputs into examples/ (run once, needs internet; the app itself does not).

    python scripts/download_unseen.py

Fixed date range (2 Jan - 31 Dec 2025), so anyone re-running this gets the same files.
None of these are in the training data (Kaggle S&P 500, Feb 2013 - Feb 2018):

  TSLA_2025      stock not in the dataset (joined the S&P 500 in Dec 2020)
  AAPL_2025      a training stock, 8 years later            -> time shift
  SPY_2025       an index ETF, not a single stock            -> instrument shift
  HSBA_L_2025    HSBC on the London Stock Exchange (GBp)     -> market shift

Source: Yahoo Finance via the yfinance package; falls back to Stooq's CSV download.
The files are NOT committed to the repository (see .gitignore): this script recreates them.
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_io import read_price_csv  # noqa: E402

START, END = "2025-01-01", "2025-12-31"
TICKERS = {  # file name: (Yahoo symbol, Stooq symbol)
    "TSLA_2025": ("TSLA", "tsla.us"),
    "AAPL_2025": ("AAPL", "aapl.us"),
    "SPY_2025": ("SPY", "spy.us"),
    "HSBA_L_2025": ("HSBA.L", "hsba.uk"),
}
COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def from_yahoo(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(symbol, start=START, end="2026-01-01", interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError("no rows returned")
    if isinstance(df.columns, pd.MultiIndex):          # newer yfinance returns (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"index": "Date", "Datetime": "Date"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    return df[COLS]


def from_stooq(symbol: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={symbol}&d1={START.replace('-', '')}&d2={END.replace('-', '')}&i=d"
    with urllib.request.urlopen(url, timeout=30) as r:
        text = r.read().decode("utf-8", "replace")
    if not text.startswith("Date"):
        raise RuntimeError(text.strip()[:80] or "empty response")
    return pd.read_csv(io.StringIO(text))[COLS]


def main():
    out_dir = ROOT / "examples"
    out_dir.mkdir(exist_ok=True)
    failed = []
    for name, (yahoo, stooq) in TICKERS.items():
        df, source, errors = None, None, []
        for label, fetch, sym in (("Yahoo Finance", from_yahoo, yahoo), ("Stooq", from_stooq, stooq)):
            try:
                df, source = fetch(sym), label
                break
            except Exception as e:                       # try the next source
                errors.append(f"{label}: {e}")
        if df is None:
            failed.append(name)
            print(f"  FAILED  {name}: " + " | ".join(errors))
            continue
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        prices, info = read_price_csv(path.read_bytes(), 50)        # same check the app runs
        print(f"  OK      {name:<12} {info['rows']} days  {info['first_date']} -> {info['last_date']}  ({source})")
    if failed:
        print("\nSome downloads failed. Download those files by hand (see examples/README.md) and save them in examples/.")
        sys.exit(1)


if __name__ == "__main__":
    main()
