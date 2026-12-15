# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
"""Uploaded files: common formats are accepted, bad files give a clear message (never a crash)."""
import pandas as pd
import pytest

from src.data_io import InputError, check_extension, read_price_csv
from tests.conftest import FIXTURES, synthetic_prices

MIN = 50


def as_csv(df):
    return df.to_csv(index=False).encode()


def test_kaggle_format():
    out, info = read_price_csv(as_csv(synthetic_prices(80).assign(Name="ABC")), MIN)
    assert len(out) == 80 and info["ticker"] == "ABC"


def test_yahoo_format_uses_close_not_adj_close():
    df = synthetic_prices(80)
    y = df.rename(columns=str.title).assign(**{"Adj Close": df["close"] * 0.98})
    out, _ = read_price_csv(as_csv(y), MIN)
    assert list(out.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert out["close"].iloc[0] == pytest.approx(df["close"].iloc[0])


def test_nasdaq_format_dollars_and_newest_first():
    df = synthetic_prices(80)
    n = df.iloc[::-1].copy()
    money = lambda s: "$" + s.round(2).astype(str)       # noqa: E731
    n = pd.DataFrame({"Date": n["date"].dt.strftime("%m/%d/%Y"), "Close/Last": money(n["close"]),
                      "Volume": n["volume"].astype(int), "Open": money(n["open"]), "High": money(n["high"]), "Low": money(n["low"])})
    out, _ = read_price_csv(as_csv(n), MIN)
    assert out["date"].is_monotonic_increasing
    assert out["close"].iloc[-1] == pytest.approx(df["close"].iloc[-1], abs=0.01)


def test_volume_with_suffix():
    df = synthetic_prices(60)
    df["volume"] = ["1.5M"] * 60
    out, _ = read_price_csv(as_csv(df), MIN)
    assert out["volume"].iloc[0] == 1_500_000


@pytest.mark.parametrize("name", ["photo.png", "prices.xlsx", "noextension", ""])
def test_wrong_extension(name):
    with pytest.raises(InputError):
        check_extension(name)


@pytest.mark.parametrize("raw, fragment", [
    (b"", "empty"),
    (b"Date,Open,High,Low,Close,Volume\n", "no data rows"),
    (b"\x89PNG\r\n\x1a\n\x00\x00\x00", "binary"),
    (b"Date,Price\n2025-01-02,10\n2025-01-03,11\n", "Missing column"),
])
def test_invalid_content(raw, fragment):
    with pytest.raises(InputError, match=fragment):
        read_price_csv(raw, MIN)


def test_too_short():
    with pytest.raises(InputError, match="at least"):
        read_price_csv(as_csv(synthetic_prices(20)), MIN)


def test_multiple_tickers():
    both = pd.concat([synthetic_prices(60).assign(Name="AAA"), synthetic_prices(60).assign(Name="BBB")])
    with pytest.raises(InputError, match="different stocks"):
        read_price_csv(as_csv(both), MIN)


def test_weekly_data_rejected():
    df = synthetic_prices(80)
    df["date"] = pd.date_range("2020-01-03", periods=80, freq="W-FRI")
    with pytest.raises(InputError, match="DAILY"):
        read_price_csv(as_csv(df), MIN)


def test_every_invalid_fixture_is_rejected_with_a_message():
    files = sorted((FIXTURES / "invalid").glob("*"))
    assert len(files) >= 10
    for p in files:
        with pytest.raises(InputError) as e:
            check_extension(p.name)
            read_price_csv(p.read_bytes(), MIN)
        assert len(str(e.value)) > 15
