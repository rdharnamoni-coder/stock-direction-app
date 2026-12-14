# Unseen example inputs

Put CSV files here that are **not** from the training dataset. They appear in the app's example menu,
and `scripts/generate_evidence.py` scores every one of them.

Suggested set (each one tests something different):

| File name | What it tests |
|---|---|
| `TSLA_2025.csv` | A stock that is **not** in the training data (Tesla joined the S&P 500 in 2020, after the dataset ends) |
| `AAPL_2025.csv` | A training-set stock, but **8+ years later** (time shift) |
| `SPY_2025.csv` | An **index ETF**, not a single stock |
| `HSBA_L_2025.csv` | A **UK stock** on the London exchange (different market, currency and hours) |

Run `python scripts/download_unseen.py` (needs `pip install yfinance`) to download all four for 2 Jan – 31 Dec 2025.
If that fails, download about 1 year of **daily** prices from Yahoo Finance (Historical Data → Download), Nasdaq.com
(Historical Quotes → Download, US only) or Stooq (CSV link at the bottom of the history page).
Rename the file as above and do not edit its contents: the app reads all of those formats.
