# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Save the application's pages, rendered with the real model, to evidence/pages/ (used for the report screenshots).

    python scripts/render_pages.py

Uses Flask's test client, so no server is started. The saved pages link to /static/style.css.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import create_app  # noqa: E402

OUT = ROOT / "evidence" / "pages"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    client = create_app().test_client()
    pages = {"index.html": client.get("/"), "model_card.html": client.get("/model")}
    for p in sorted((ROOT / "examples").glob("*.csv")):                      # unseen files -> result pages
        pages[f"result_{p.stem}.html"] = client.post("/predict", data={"example": f"examples/{p.name}"})
    weekly = ROOT / "tests" / "fixtures" / "invalid" / "weekly_prices.csv"    # invalid input -> error page
    pages["error_weekly.html"] = client.post("/predict", data={"file": (io.BytesIO(weekly.read_bytes()), weekly.name)},
                                             content_type="multipart/form-data")
    for name, r in pages.items():
        (OUT / name).write_bytes(r.data)
        print(f"{name:28s} HTTP {r.status_code}")


if __name__ == "__main__":
    main()
