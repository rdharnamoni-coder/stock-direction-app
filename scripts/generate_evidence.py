"""Collect ALL Milestone 3 testing evidence in one run, with figures for the report.

    python scripts/generate_evidence.py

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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import LinearSegmentedColormap

    BG, INK, MUTED, UP, DOWN, VIOLET, SKY = "#0b1222", "#e6ecff", "#8b96b8", "#22e3c4", "#ff4d8d", "#7c5cff", "#38bdf8"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#24304d",
                         "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12})

    def style3d(ax):
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.06, 0.09, 0.16, 1.0))
            a._axinfo["grid"]["color"] = (0.47, 0.63, 1.0, 0.12)

    # Fig A - the exact input the model sees, as a 3D surface (first unseen file)
    if windows:
        name, (win, dates) = next(iter(windows.items()))
        cmap = LinearSegmentedColormap.from_list("pd", [DOWN, "#3a3f5c", UP])
        fig = plt.figure(figsize=(10, 6.2))
        ax = fig.add_subplot(projection="3d")
        X, Y = np.meshgrid(np.arange(win.shape[0]), np.arange(win.shape[1]))
        surf = ax.plot_surface(X, Y, win.T, cmap=cmap, vmin=-3, vmax=3, edgecolor=(1, 1, 1, 0.08), linewidth=0.3, antialiased=True)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=7)
        ax.set_xticks([0, win.shape[0] // 2, win.shape[0] - 1])
        ax.set_xticklabels([dates[0], dates[win.shape[0] // 2], dates[-1] + " (t)"], fontsize=8)
        ax.set_zlabel("standardised value (z)")
        ax.view_init(elev=32, azim=-58)
        style3d(ax)
        fig.colorbar(surf, shrink=0.55, pad=0.08, label="z vs training mean")
        ax.set_title(f"Input window for {name}: {win.shape[0]} days x {win.shape[1]} features", color=INK)
        fig.savefig(OUT / "fig_input_window_3d.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    ok = [u for u in ev["unseen"] if "error" not in u and u.get("bt_n")]
    # Fig B - unseen files x methods, accuracy as 3D bars
    if ok:
        methods = [("This model", "bt_model_acc", UP), ("Reversal rule", "bt_reversal_acc", VIOLET), ("Always UP", "bt_always_up_acc", SKY)]
        fig = plt.figure(figsize=(10, 6.2))
        ax = fig.add_subplot(projection="3d")
        for j, (label, key, col) in enumerate(methods):
            xs = np.arange(len(ok))
            zs = np.array([u[key] * 100 for u in ok])
            ax.bar3d(xs - 0.3, np.full(len(ok), j) - 0.3, np.full(len(ok), 40), 0.6, 0.6, zs - 40, color=col, alpha=0.85, shade=True)
        xx, yy = np.meshgrid([-0.6, len(ok) - 0.4], [-0.6, len(methods) - 0.4])
        ax.plot_surface(xx, yy, np.full_like(xx, 50.0), color="#ffffff", alpha=0.10)
        ax.set_xticks(range(len(ok)))
        ax.set_xticklabels([Path(u["file"]).stem for u in ok], fontsize=8, rotation=10)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([m[0] for m in methods], fontsize=8)
        ax.set_zlim(40, 65)
        ax.set_zlabel("accuracy on the file's own history (%)")
        ax.view_init(elev=24, azim=-60)
        style3d(ax)
        ax.set_title("Unseen files: model vs baselines (translucent plane = 50% coin flip)", color=INK)
        fig.savefig(OUT / "fig_unseen_accuracy_3d.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

        # Fig C - CPU milliseconds per pipeline stage x file, 3D bars
        stages = [("model forward", "forward"), ("scale + window", "scale_window"), ("clean", "clean"),
                  ("features", "features"), ("read + validate", "read_validate")]     # small stages in front
        colours = cm.cool(np.linspace(0.1, 0.9, len(stages)))
        fig = plt.figure(figsize=(10, 6.2))
        ax = fig.add_subplot(projection="3d")
        for j, (label, key) in enumerate(stages):
            zs = np.array([u["timing_ms"][key] for u in ok])
            ax.bar3d(np.arange(len(ok)) - 0.3, np.full(len(ok), j) - 0.3, np.zeros(len(ok)), 0.6, 0.6, zs,
                     color=colours[j], alpha=0.9, shade=True)
        ax.set_xticks(range(len(ok)))
        ax.set_xticklabels([Path(u["file"]).stem for u in ok], fontsize=8, rotation=10)
        ax.set_yticks(range(len(stages)))
        ax.set_yticklabels([s[0] for s in stages], fontsize=8)
        ax.set_zlabel("median ms (30 runs)")
        ax.view_init(elev=26, azim=-52)
        style3d(ax)
        ax.set_title("Where one prediction's CPU time goes", color=INK)
        fig.savefig(OUT / "fig_latency_3d.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    # Fig D - parity: notebook vs app probability per case
    if ev["parity"]:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(ev["parity"]))
        nb = [c["prob_up_notebook"] for c in ev["parity"]]
        app = [c["prob_up_app"] for c in ev["parity"]]
        ax.bar(x - 0.18, nb, 0.36, color=VIOLET, label="notebook (Colab, training pipeline)")
        ax.bar(x + 0.18, app, 0.36, color=UP, label="application (laptop CPU)")
        for i, c in enumerate(ev["parity"]):
            ax.text(i, max(nb[i], app[i]) + 0.01, f"|diff| = {c['abs_diff']:.1e}", ha="center", color=INK, fontsize=9)
        ax.axhline(0.5, color=MUTED, ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c['ticker']}\n{c['last_input_date']}" for c in ev["parity"]])
        ax.set_ylabel("P(UP)")
        ax.set_ylim(0, max(nb + app) + 0.08)
        ax.legend(frameon=False, loc="upper left")
        ax.set_title("Parity: the same three inputs, the same probabilities", color=INK)
        fig.savefig(OUT / "fig_parity.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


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
    main()
