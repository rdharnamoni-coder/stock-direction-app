# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Flask routes only. No model code lives here: see src/inference.py.

Run:  python app.py      then open http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from src.charts import gauge_svg, heatmap_svg, price_chart_svg
from src.data_io import InputError, check_extension, read_price_csv

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
EXAMPLE_DIRS = {"examples": ROOT / "examples", "parity": ROOT / "tests" / "fixtures" / "parity"}
MAX_UPLOAD_MB = 2


def list_examples() -> list[dict]:
    out = []
    for key, folder in EXAMPLE_DIRS.items():
        for p in sorted(folder.glob("*.csv")):
            note = "unseen data" if key == "examples" else "dataset, validation period"
            out.append({"id": f"{key}/{p.name}", "label": f"{p.stem}  ·  {note}", "path": p})
    return out


def create_app(predictor=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    if predictor is None:
        from src.inference import Predictor          # imported here so tests can inject a stand-in
        predictor = Predictor(MODEL_DIR)
    app.config["PREDICTOR"] = predictor

    @app.context_processor
    def common():
        return {"cfg": predictor.cfg, "validation": predictor.validation, "n_params": predictor.n_params}

    def home(error=None, status=200):
        return render_template("index.html", error=error, examples=list_examples(),
                               min_rows=predictor.min_rows, max_mb=MAX_UPLOAD_MB), status

    def load_request_file():
        """(bytes, display name) from either an upload or a chosen example."""
        example_id = request.form.get("example", "")
        if example_id:
            match = {e["id"]: e for e in list_examples()}.get(example_id)
            if match is None:
                raise InputError("That example file was not found.")
            return match["path"].read_bytes(), match["path"].name
        f = request.files.get("file")
        if f is None or f.filename == "":
            raise InputError("No file was selected. Choose a .csv file with daily prices, or pick an example.")
        check_extension(f.filename)
        return f.read(), f.filename

    def run_prediction():
        t0 = time.perf_counter()
        raw, name = load_request_file()
        prices, info = read_price_csv(raw, predictor.min_rows)
        read_ms = (time.perf_counter() - t0) * 1e3
        try:
            result = predictor.predict(prices)
        except ValueError as e:                     # e.g. too few rows left after cleaning
            raise InputError(f"The file could not be used: {e}.")
        result["timings_ms"] = {"read_validate": read_ms, **result["timings_ms"]}
        return result, info, name

    @app.get("/")
    def index():
        return home()

    @app.post("/predict")
    def predict():
        try:
            r, info, name = run_prediction()
        except InputError as e:
            return home(error=str(e), status=400)
        dates = [d.date().isoformat() for d in r["closes"]["date"].tail(predictor.lookback)]
        return render_template(
            "result.html", r=r, info=info, filename=name, classes=predictor.classes,
            gauge=gauge_svg(r["p_up"], r["label"]),
            heatmap=heatmap_svg(r["window"], predictor.cfg["features"], dates),
            price_svg=price_chart_svg(r["closes"], predictor.lookback))

    @app.post("/api/predict")
    def api_predict():
        try:
            r, info, name = run_prediction()
        except InputError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        r = {k: v for k, v in r.items() if k not in ("closes", "window")}
        return jsonify({"ok": True, "file": name, "input": info, **r})

    @app.get("/model")
    def model_card():
        return render_template("model.html")

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "model": predictor.cfg["model_class"], "params": predictor.n_params})

    @app.errorhandler(413)
    def too_large(_):
        msg = f"The file is larger than {MAX_UPLOAD_MB} MB. Upload a CSV of one stock's daily prices."
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": msg}), 413
        return home(error=msg, status=413)

    @app.errorhandler(Exception)
    def unexpected(e):                              # last resort: never show a stack trace to a user
        if isinstance(e, HTTPException):
            return e
        app.logger.exception("Unexpected error")
        msg = "Something went wrong while processing this file. Check that it is a daily price CSV and try again."
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": msg}), 500
        return home(error=msg, status=500)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
