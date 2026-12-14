# Milestone 3 testing evidence
Generated 2026-12-14T21:55:13 on Linux 6.8.0-149-generic, CPU aarch64, Python 3.10.12, PyTorch 2.8.0+cpu (4 threads). Model LSTMOnly, 53,697 parameters.

## 1. Parity check (notebook vs application)

| Case | Ticker | Last input day | P(UP) notebook | P(UP) app | Abs. difference | 3 d.p. |
|---|---|---|---|---|---|---|
| 1 | MU | 2017-01-19 | 0.204527 | 0.204527 | 2.3e-07 | PASS |
| 2 | CMCSA | 2017-02-22 | 0.502172 | 0.502172 | 3.5e-07 | PASS |
| 3 | BAC | 2016-07-05 | 0.849065 | 0.849065 | 2.9e-07 | PASS |

## 2. Unseen inputs (not from the training dataset)

| File | Rows (dates) | Prediction | P(UP) | Confidence | Model / reversal / always-UP on the file's history (n) |
|---|---|---|---|---|---|
| AAPL_2025.csv | 250 (2025-01-02 – 2025-12-31) | **DOWN** for the day after 2025-12-31 | 40.0% | unusually high | 52.0% [95% CI 45.1–58.8] / 46.5% / 54.5% (n=200) |
| HSBA_L_2025.csv | 253 (2025-01-02 – 2025-12-31) | **DOWN** for the day after 2025-12-31 | 38.6% | unusually high | 48.8% [95% CI 42.0–55.6] / 43.8% / 62.1% (n=203) |
| SPY_2025.csv | 250 (2025-01-02 – 2025-12-31) | **UP** for the day after 2025-12-31 | 50.0% | very low | 51.5% [95% CI 44.6–58.3] / 47.5% / 57.5% (n=200) |
| TSLA_2025.csv | 250 (2025-01-02 – 2025-12-31) | **UP** for the day after 2025-12-31 | 53.6% | moderate | 53.0% [95% CI 46.1–59.8] / 51.0% / 54.0% (n=200) |

## 3. Invalid inputs

| File | HTTP status | Message shown to the user |
|---|---|---|
| empty.csv | 400 | The file is empty. |
| header_only.csv | 400 | The file has a header but no data rows. |
| missing_columns.csv | 400 | Missing column(s): open, high, low, volume. The file needs Date, Open, High, Low, Close and Volume columns. Columns found: date, close. |
| non_numeric_close.csv | 400 | The Close column contains no numbers. |
| notes.csv | 400 | Missing column(s): date, open, high, low, close, volume. The file needs Date, Open, High, Low, Close and Volume columns. Columns found: Dear diary,  today the market went up.. |
| photo.png | 400 | 'photo.png' is not a CSV file. Upload a .csv file of daily prices (for example, downloaded from Yahoo Finance or Nasdaq.com). |
| spreadsheet.xlsx | 400 | 'spreadsheet.xlsx' is not a CSV file. Upload a .csv file of daily prices (for example, downloaded from Yahoo Finance or Nasdaq.com). |
| too_short.csv | 400 | The file has 10 trading days, but the model needs at least 50 (the rolling features need a warm-up period before the model's input window). Download about 3 months or more of daily prices. |
| two_stocks.csv | 400 | The file contains 2 different stocks (AAA, BBB). Upload one stock per file. |
| weekly_prices.csv | 400 | The rows are about 7 days apart. The model needs DAILY prices, not weekly or monthly data. |
| big.csv (3 MB) | 413 | The file is larger than 2 MB. Upload a CSV of one stock's daily prices. |

## 4. CPU time for one prediction

100 runs on `AAPL_2025.csv` after 5 warm-up runs (medians).

| Stage | Median (ms) |
|---|---|
| Read and validate CSV | 2.36 |
| Clean (training rules) | 0.98 |
| Features | 2.32 |
| Scale and window | 0.25 |
| Model forward pass | 0.42 |
| **End to end** | **6.5** (95th percentile 6.7) |
