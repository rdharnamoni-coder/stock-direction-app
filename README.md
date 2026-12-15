# DIRECTION·AI — next-day stock direction, on your CPU

![tests](https://github.com/rdharnamoni-coder/stock-direction-app/actions/workflows/tests.yml/badge.svg)

A Flask web application that takes one stock's recent daily prices (a CSV file) and returns the probability that the
**next trading day's close will be higher** than the last close, using an LSTM trained in PyTorch on Google Colab.
It runs locally on a CPU, needs no internet connection, and says plainly how weak the signal is.

> Educational prototype for CMP020L016 Deep Learning Applications (University of Roehampton). **Not financial advice.**

![architecture](docs/architecture.png)

## Run it

**One command (macOS / Linux):** `bash run_all.sh` creates the environment, downloads the unseen test files,
runs the 48 tests, writes `evidence/` and starts the app.

Or step by step. Python 3.10–3.12, no GPU needed. Commands copied from a terminal session (macOS / Linux):

```bash
git clone https://github.com/rdharnamoni-coder/stock-direction-app.git
cd stock-direction-app
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>, then drop a CSV file onto the page or pick an example.

**Unseen test files.** `pip install yfinance && python scripts/download_unseen.py` downloads TSLA, AAPL, SPY and
HSBA.L daily prices for 2025 into `examples/` (fixed dates, so the files are reproducible). They are not committed.

**Input format.** One stock, daily rows, columns `Date, Open, High, Low, Close, Volume`; at least 50 trading days.
Files downloaded from Yahoo Finance, Nasdaq.com, Stooq or the Kaggle dataset work without editing.

## Test it

```bash
python -m pytest -v                    # 48 tests: preprocessing, file checks, metrics, routes, parity
python scripts/generate_evidence.py    # writes evidence/evidence.md + figures (parity, unseen, invalid, CPU time)
```

The same tests run on a clean machine on every push (GitHub Actions, badge above).

| What is tested | Where |
|---|---|
| Parity: 3 inputs give the same P(UP) in the notebook and the app, to 3 d.p. | `tests/test_parity.py` |
| Features never use future data; 50 rows reproduce the full-history window | `tests/test_preprocessing.py` |
| Yahoo / Nasdaq / Kaggle formats; 10 kinds of invalid file → message, not crash | `tests/test_data_io.py`, `tests/test_app.py` |
| Routes, JSON API, deterministic output, 2 MB upload limit | `tests/test_app.py` |

## What is in the repository

```
app.py                  Flask routes only (no model code)
src/data_io.py          read + validate the uploaded CSV
src/preprocessing.py    the training notebook's cleaning, features and scaling - parameters from config.json
src/model.py            the model classes from the notebook, built from config.json
src/inference.py        Predictor: loads artefacts once, predict(), per-stage timing
src/evaluation.py       ROC-AUC, Wilson intervals, baselines, confidence wording (pure NumPy)
src/charts.py           server-side SVG: gauge, input heat-map, price chart
templates/, static/     the interface: dark design with CSS animations (no external libraries, works offline;
                        all motion stops under the browser's reduced-motion setting)
model/                  best_model.pth, config.json, classes.json, validation_summary.json
tests/                  pytest suite + fixtures (parity cases, invalid files)
scripts/generate_evidence.py   Milestone 3 evidence tables and figures (--figures-only redraws the figures)
scripts/render_pages.py        saves the app's pages, rendered by the real model, to evidence/pages/
notebook/training.ipynb        Milestone 2: data, model, training, fine-tuning, export
notebook/m3_export_for_app.ipynb  validation check, calibration bins, parity cases
examples/               unseen CSV files (not from the training data)
```

Nothing that training decided is typed into the application: the feature list, scaler statistics, look-back,
threshold and architecture are all read from `model/config.json`, which the notebook wrote.

## Model, data and results

- **Model:** LSTM (2 layers, 64 hidden units, 53,697 parameters) on a 30-day window of 13 price and volume features.
  It was chosen over a hybrid LSTM–Transformer, which did not do better in Milestone 2.
- **Data:** [S&P 500 stock data](https://www.kaggle.com/datasets/camnugent/sandp500) by C. Nugent, Kaggle, licence
  CC0 Public Domain. 100 most liquid stocks; chronological split by label date (train to 30 Jun 2016, validation to
  31 Mar 2017, test locked until the final evaluation). The dataset is **not** committed; the notebooks download it.
- **Validation result (Milestone 2, 3 seeds, reproduced in the Milestone 3 run):** ROC-AUC 0.5262 ± 0.0005. The exported
  model (seed 123) is right 51.8% of the time on 18,900 validation days, against 52.6% for the one-line reversal rule
  ("UP after a down day") and 51.5% for always-UP. Accuracy rises with confidence: 49.8% within 1 point of 50%,
  55.9% beyond 8 points (1,125 cases).

## Milestone 3 testing evidence

Full tables and figures: [`evidence/evidence.md`](evidence/evidence.md) (regenerate with `python scripts/generate_evidence.py`).

| Check | Result |
|---|---|
| Parity, notebook vs app (3 cases) | identical to 3.5 × 10⁻⁷ (tolerance 10⁻³) |
| Unseen 2025 files (TSLA, AAPL, SPY, HSBA.L) | predicted; model beats the reversal rule on all four, loses to always-UP, all 95% CIs include 50% |
| Invalid inputs (11 kinds) | all answered with a message (HTTP 400/413), no crash |
| CPU time, one prediction | 6.5 ms end to end (forward pass 0.42 ms), MacBook CPU |
| Automated tests | 48 passed |

![Unseen files, input window and CPU time](evidence/fig_unseen_evidence.png)

## Limitations

- Daily direction is close to random; the model's edge over a coin flip is about one percentage point.
- Survivorship bias: trained only on companies still in the S&P 500 in 2018.
- Trained on 2013–2016 US large caps; other markets, ETFs and recent years are a domain shift.
- Prices and volume only: no news, earnings or trading costs.

## Troubleshooting

- `pip` cannot find `torch==2.8.0`: use Python 3.10–3.12. On an Intel Mac, PyTorch stopped publishing wheels after
  2.2, so install `torch==2.2.2` and `numpy<2`.
- `FileNotFoundError: model/best_model.pth`: copy the exported files into `model/` (see the export notebook).

## Credits

- Data: C. Nugent, *S&P 500 stock data*, Kaggle (CC0).
- Built with PyTorch, Flask, pandas and NumPy. The `roc_auc` and Wilson-interval helpers follow their standard
  textbook definitions; no code was copied from tutorials.
- Generative AI (Claude, Anthropic) was used as an assistant for code structure, tests and interface design. All of it
  was read, run, tested and adapted by the author, and is declared in the report's AI-use statement.
