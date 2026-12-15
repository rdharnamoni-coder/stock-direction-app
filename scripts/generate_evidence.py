# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Collect ALL Milestone 3 testing evidence in one run, with figures for the report.

    python scripts/generate_evidence.py                  # measure everything, then draw the figures
    python scripts/generate_evidence.py --figures-only   # redraw the figures from evidence/evidence.json

Writes evidence/evidence.md, evidence/evidence.json and evidence/fig_*.png:
  1. Parity      tests/fixtures/parity/*.csv through the app vs the notebook's probabilities
  2. Unseen      every CSV in examples/ (data NOT from the training dataset)
  3. Invalid     every file in tests/fixtures/invalid/, posted to the real Flask app
  4. CPU time    one prediction, 100 repeats, per pipeline stage, on this machine
"""
from __future__ import annotations

import io
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app import create_app  # noqa: E402
from src.data_io import read_price_csv  # noqa: E402
from src.inference import Predictor  # noqa: E402

OUT = ROOT / "evidence"
STAGES = ["clean", "features", "scale_window", "forward"]


def median_stage_times(pred, raw: bytes, runs: int) -> dict:
    """Median ms per stage, including CSV reading, over `runs` repeats (after 5 warm-ups)."""
    rec = {k: [] for k in ["read_validate", *STAGES, "total"]}
    for i in range(runs + 5):
        t0 = time.perf_counter()
        prices, _ = read_price_csv(raw, pred.min_rows)
        t1 = time.perf_counter()
        r = pred.predict(prices, with_backtest=False)
        t2 = time.perf_counter()
        if i >= 5:
            rec["read_validate"].append((t1 - t0) * 1e3)
            for k in STAGES:
                rec[k].append(r["timings_ms"][k])
            rec["total"].append((t2 - t0) * 1e3)
    out = {k: statistics.median(v) for k, v in rec.items()}
    out["total_p95"] = sorted(rec["total"])[int(0.95 * (len(rec["total"]) - 1))]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    pred = Predictor(ROOT / "model")
    ev = {"generated": datetime.now().isoformat(timespec="seconds"),
          "machine": {"python": platform.python_version(), "torch": torch.__version__,
                      "os": f"{platform.system()} {platform.release()}", "cpu": platform.processor() or platform.machine(),
                      "torch_threads": torch.get_num_threads()},
          "model": {"class": pred.cfg["model_class"], "params": pred.n_params, "lookback": pred.lookback}}

    # 1. parity ----------------------------------------------------------------------
    ev["parity"] = []
    exp_file = ROOT / "tests/fixtures/parity/parity_expected.json"
    if exp_file.exists():
        for case in json.loads(exp_file.read_text()):
            prices, _ = read_price_csv((exp_file.parent / case["file"]).read_bytes(), pred.min_rows)
            r = pred.predict(prices, with_backtest=False)
            d = abs(r["p_up"] - case["prob_up_notebook"])
            ev["parity"].append({**case, "prob_up_app": round(r["p_up"], 6), "abs_diff": d, "pass_3dp": d < 1e-3})

    # 2. unseen inputs ----------------------------------------------------------------
    ev["unseen"], windows = [], {}
    for p in sorted((ROOT / "examples").glob("*.csv")):
        try:
            prices, info = read_price_csv(p.read_bytes(), pred.min_rows)
            r = pred.predict(prices)
            b = r.get("backtest", {})
            windows[p.stem] = (r["window"], r["closes"]["date"].tail(pred.lookback).dt.strftime("%b %d").tolist())
            ev["unseen"].append({"file": p.name, "rows": info["rows"], "from": info["first_date"], "to": info["last_date"],
                                 "prediction": r["label"], "p_up": round(r["p_up"], 4), "confidence": r["confidence"],
                                 "for_day_after": r["last_date"], "extreme_share": round(r["extreme_share"], 3),
                                 "calibration_accuracy": (r["calibration"] or {}).get("accuracy"),
                                 "bt_n": b.get("n"), "bt_model_acc": b.get("model_acc"), "bt_ci": b.get("model_acc_ci"),
                                 "bt_reversal_acc": b.get("reversal_acc"), "bt_always_up_acc": b.get("always_up_acc"),
                                 "bt_auc": b.get("model_auc"),
                                 "timing_ms": median_stage_times(pred, p.read_bytes(), 30)})
        except Exception as e:                                      # report, never hide
            ev["unseen"].append({"file": p.name, "error": str(e)})

    # 3. invalid inputs through the real Flask app --------------------------------------
    client = create_app(pred).test_client()
    ev["invalid"] = []
    cases = [(p.name, p.read_bytes()) for p in sorted((ROOT / "tests/fixtures/invalid").glob("*"))]
    cases.append(("big.csv (3 MB)", b"a" * 3 * 1024 * 1024))
    for name, data in cases:
        r = client.post("/api/predict", data={"file": (io.BytesIO(data), name.split(" ")[0])},
                        content_type="multipart/form-data")
        ev["invalid"].append({"file": name, "status": r.status_code, "message": r.get_json().get("error")})

    # 4. CPU time for one prediction ----------------------------------------------------
    sample = next(iter(sorted((ROOT / "examples").glob("*.csv"))), None) or \
        next(iter(sorted((ROOT / "tests/fixtures/parity").glob("*.csv"))), None)
    if sample is not None:
        ev["timing_ms"] = {"file": sample.name, "runs": 100, **median_stage_times(pred, sample.read_bytes(), 100)}

    (OUT / "evidence.json").write_text(json.dumps(ev, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (OUT / "evidence.md").write_text(to_markdown(ev))
    make_figures(ev, windows, pred.cfg["features"])
    print(to_markdown(ev))
    print(f"\nWritten to {OUT}/ : evidence.md, evidence.json, " + ", ".join(sorted(p.name for p in OUT.glob('fig_*.png'))))


# ---------------------------------------------------------------- figures (report)
def make_figures(ev, windows, features):
    """Report figures in the same style as the Milestone 2 notebook (training.ipynb):
    matplotlib defaults, light grid, the notebook's colours, panel titles (a), (b), (c)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})   # as in training.ipynb
    BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#999999"

    # Fig. 5 - parity: notebook vs app probability for the three cases
    if ev["parity"]:
        cases = ev["parity"]
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        x, w = np.arange(len(cases)), 0.38
        nb = [c["prob_up_notebook"] for c in cases]
        app = [c["prob_up_app"] for c in cases]
        ax.bar(x - w / 2, nb, w, color=BLUE, label="notebook (Colab)")
        ax.bar(x + w / 2, app, w, color=ORANGE, label="application (CPU)")
        for i, c in enumerate(cases):
            ax.text(i, max(nb[i], app[i]) + 0.01, f"{c['prob_up_app']:.3f}\n|diff| {c['abs_diff']:.1e}",
                    ha="center", va="bottom", fontsize=9)
        ax.axhline(0.5, color="k", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c['ticker']}\n{c['last_input_date']}" for c in cases])
        ax.set_ylabel("P(UP)")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title("Parity: P(UP) in the notebook and the app")
        plt.tight_layout()
        fig.savefig(OUT / "fig_parity.png", dpi=200)
        plt.close(fig)

    ok = [u for u in ev["unseen"] if "error" not in u and u.get("bt_n")]
    if not (ok and windows):
        return
    names = [Path(u["file"]).stem.replace("_2025", "").replace("_L", ".L") for u in ok]
    x = np.arange(len(ok))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.1, 1.3, 1.15]})

    # (a) unseen files: model (95% Wilson interval) vs the two baselines
    w = 0.27
    m = np.array([u["bt_model_acc"] for u in ok])
    ci = np.array([u["bt_ci"] for u in ok])
    ax[0].bar(x - w, m, w, color=BLUE, label="this model", yerr=[m - ci[:, 0], ci[:, 1] - m], capsize=3,
              error_kw={"lw": 1})
    ax[0].bar(x, [u["bt_reversal_acc"] for u in ok], w, color=ORANGE, label="reversal rule")
    ax[0].bar(x + w, [u["bt_always_up_acc"] for u in ok], w, color=GREY, label="always UP")
    ax[0].axhline(0.5, c="k", ls=":")
    ax[0].set_ylim(0.35, 0.80)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names)
    ax[0].set_ylabel(f"accuracy, last {ok[0]['bt_n']} days")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].set_title("(a) Unseen files: model vs baselines")

    # (b) the exact scaled input the model saw - drawn like "One input sample" in training.ipynb
    name = "AAPL_2025" if "AAPL_2025" in windows else next(iter(windows))
    win, dates = windows[name]
    p_up = next((u["p_up"] for u in ok if Path(u["file"]).stem == name), float("nan"))
    im = ax[1].imshow(np.asarray(win).T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax[1].set_yticks(range(len(features)))
    ax[1].set_yticklabels(features, fontsize=8)
    ax[1].set_xlabel(f"day in window ({len(dates) - 1} = day t, {dates[-1]})")
    ax[1].set_title(f"(b) {name} input, P(UP) = {p_up:.3f}")
    ax[1].grid(False)
    plt.colorbar(im, ax=ax[1], fraction=0.04)

    # (c) where one prediction's CPU time goes, per file (stacked medians, 30 runs)
    stages = [("read + validate", "read_validate", BLUE), ("clean", "clean", ORANGE), ("features", "features", GREEN),
              ("scale + window", "scale_window", RED), ("forward pass", "forward", PURPLE)]
    bottom = np.zeros(len(ok))
    for label, key, col in stages:
        v = np.array([u["timing_ms"][key] for u in ok])
        ax[2].bar(x, v, 0.6, bottom=bottom, color=col, label=label)
        bottom += v
    for i, b in enumerate(bottom):
        ax[2].text(i, b, f"{b:.1f}", ha="center", va="bottom", fontsize=8)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(names)
    ax[2].set_ylabel("median ms per stage (30 runs)")
    ax[2].set_ylim(0, bottom.max() * 1.45)
    ax[2].legend(fontsize=7, ncol=2, loc="upper left", handlelength=1.0, columnspacing=0.7, borderaxespad=0.3)
    ax[2].set_title("(c) CPU time per pipeline stage")

    plt.tight_layout()
    fig.savefig(OUT / "fig_unseen_evidence.png", dpi=200)
    plt.close(fig)


def figures_only():
    """Redraw the figures from evidence/evidence.json without measuring anything again.
    Only the input windows are recomputed (the model is deterministic, so they are identical)."""
    ev = json.loads((OUT / "evidence.json").read_text())
    pred = Predictor(ROOT / "model")
    windows = {}
    for p in sorted((ROOT / "examples").glob("*.csv")):
        prices, _ = read_price_csv(p.read_bytes(), pred.min_rows)
        r = pred.predict(prices, with_backtest=False)
        windows[p.stem] = (r["window"], r["closes"]["date"].tail(pred.lookback).dt.strftime("%b %d").tolist())
    make_figures(ev, windows, pred.cfg["features"])
    print("Figures redrawn in", OUT, ":", ", ".join(sorted(p.name for p in OUT.glob("fig_*.png"))))


# ---------------------------------------------------------------- markdown
def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def to_markdown(ev):
    m = ev["machine"]
    L = ["# Milestone 3 testing evidence",
         f"Generated {ev['generated']} on {m['os']}, CPU {m['cpu']}, Python {m['python']}, PyTorch {m['torch']} "
         f"({m['torch_threads']} threads). Model {ev['model']['class']}, {ev['model']['params']:,} parameters.", "",
         "## 1. Parity check (notebook vs application)", "",
         "| Case | Ticker | Last input day | P(UP) notebook | P(UP) app | Abs. difference | 3 d.p. |", "|---|---|---|---|---|---|---|"]
    for i, c in enumerate(ev["parity"], 1):
        L.append(f"| {i} | {c['ticker']} | {c['last_input_date']} | {c['prob_up_notebook']:.6f} | {c['prob_up_app']:.6f} | "
                 f"{c['abs_diff']:.1e} | {'PASS' if c['pass_3dp'] else 'FAIL'} |")
    if not ev["parity"]:
        L.append("| – | parity fixtures missing: run notebook/m3_export_for_app.ipynb | | | | | |")
    L += ["", "## 2. Unseen inputs (not from the training dataset)", "",
          "| File | Rows (dates) | Prediction | P(UP) | Confidence | Model / reversal / always-UP on the file's history (n) |",
          "|---|---|---|---|---|---|"]
    for u in ev["unseen"]:
        if "error" in u:
            L.append(f"| {u['file']} | ERROR: {u['error']} | | | | |")
            continue
        ci = f" [95% CI {u['bt_ci'][0] * 100:.1f}–{u['bt_ci'][1] * 100:.1f}]" if u.get("bt_ci") else ""
        L.append(f"| {u['file']} | {u['rows']} ({u['from']} – {u['to']}) | **{u['prediction']}** for the day after {u['for_day_after']} | "
                 f"{u['p_up'] * 100:.1f}% | {u['confidence']} | {pct(u['bt_model_acc'])}{ci} / {pct(u['bt_reversal_acc'])} / "
                 f"{pct(u['bt_always_up_acc'])} (n={u['bt_n']}) |")
    if not ev["unseen"]:
        L.append("| – | add CSV files to examples/ (see README) | | | | |")
    L += ["", "## 3. Invalid inputs", "", "| File | HTTP status | Message shown to the user |", "|---|---|---|"]
    L += [f"| {v['file']} | {v['status']} | {v['message']} |" for v in ev["invalid"]]
    if "timing_ms" in ev:
        t = ev["timing_ms"]
        L += ["", "## 4. CPU time for one prediction", "", f"{t['runs']} runs on `{t['file']}` after 5 warm-up runs (medians).", "",
              "| Stage | Median (ms) |", "|---|---|",
              f"| Read and validate CSV | {t['read_validate']:.2f} |", f"| Clean (training rules) | {t['clean']:.2f} |",
              f"| Features | {t['features']:.2f} |", f"| Scale and window | {t['scale_window']:.2f} |",
              f"| Model forward pass | {t['forward']:.2f} |",
              f"| **End to end** | **{t['total']:.1f}** (95th percentile {t['total_p95']:.1f}) |"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    figures_only() if "--figures-only" in sys.argv[1:] else main()
