# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""End-to-end tests of the Flask routes with the REAL exported model: smoke test + invalid inputs."""
import io

import pytest

from tests.conftest import FIXTURES, needs_model, synthetic_prices

pytestmark = needs_model
INVALID = sorted((FIXTURES / "invalid").glob("*"))


@pytest.fixture(scope="module")
def client():
    from app import create_app
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def upload(client, data: bytes, name="prices.csv", url="/predict"):
    return client.post(url, data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def test_home_and_model_card(client):
    assert b"not financial advice" in client.get("/").data.lower()
    assert client.get("/model").status_code == 200
    assert client.get("/health").get_json()["ok"] is True


def test_smoke_prediction_page(client):
    r = upload(client, synthetic_prices(120).to_csv(index=False).encode())
    assert r.status_code == 200
    page = r.data.lower()
    assert b"p(up)" in page and b"what this is for" in page and b"inference trace" in page


def test_api_prediction(client):
    j = upload(client, synthetic_prices(120).to_csv(index=False).encode(), url="/api/predict").get_json()
    assert j["ok"] and 0.0 <= j["p_up"] <= 1.0 and j["label"] in ("UP", "DOWN")
    assert j["backtest"]["n"] > 0 and j["inference_ms"] > 0


def test_prediction_is_deterministic(client):
    data = synthetic_prices(120, seed=7).to_csv(index=False).encode()
    a = upload(client, data, url="/api/predict").get_json()["p_up"]
    b = upload(client, data, url="/api/predict").get_json()["p_up"]
    assert a == b


@pytest.mark.parametrize("path", INVALID, ids=[p.name for p in INVALID])
def test_invalid_file_gives_message_not_crash(client, path):
    r = upload(client, path.read_bytes(), name=path.name)
    assert r.status_code == 400 and b"could not be used" in r.data
    j = upload(client, path.read_bytes(), name=path.name, url="/api/predict").get_json()
    assert j["ok"] is False and len(j["error"]) > 15


def test_no_file_selected(client):
    r = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and b"No file was selected" in r.data


def test_file_too_large(client):
    r = upload(client, b"a" * (3 * 1024 * 1024))
    assert r.status_code == 413 and b"larger than" in r.data
