import os
import subprocess
import sys

import pandas as pd
import pytest

from photontest.data import load_yfinance, load_yfinance_multiple


class _FailingTicker:
    def history(self, *args, **kwargs):
        raise RuntimeError("network down")


def _sample_symbol_frame(symbol: str) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    return pd.DataFrame(
        {
            "symbol": [symbol] * len(dates),
            "O": [1.0, 2.0, 3.0],
            "H": [1.5, 2.5, 3.5],
            "L": [0.5, 1.5, 2.5],
            "C": [1.2, 2.2, 3.2],
            "V": [10.0, 20.0, 30.0],
        },
        index=dates,
    )


def test_load_yfinance_raises_when_synthetic_fallback_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _FailingTicker())

    with pytest.raises(ValueError, match="synthetic fallback is disabled"):
        load_yfinance("SPY", period="1mo", allow_synthetic=False)


def test_load_yfinance_raises_by_DEFAULT_without_any_flag(monkeypatch) -> None:
    """The default must fail closed — this is the assertion that was missing.

    The two tests around this one pin `allow_synthetic=False` and `allow_synthetic=True`
    explicitly, so both passed while the *default* silently substituted a random walk. That
    left KNOWN_BUGS Bug 8 recorded as fixed ("the default raises") with no test holding the
    default to it, and the sibling `load_yfinance_multiple` already defaulting to False.
    """
    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _FailingTicker())

    with pytest.raises(ValueError, match="synthetic fallback is disabled"):
        load_yfinance("SPY", period="1mo")


def test_load_yfinance_multiple_raises_when_no_symbol_loads(monkeypatch) -> None:
    """The multi-symbol contract differs on purpose, and it is the sound one.

    A per-symbol failure is logged and collected rather than raised — reasonable, since one
    bad ticker should not abort a universe. But it raises when *nothing* loaded, and a
    partial load is recorded in the frame's attrs (see the next test) rather than passed off
    as complete. Both behaviours are asserted so neither can quietly become a silent empty
    or silently truncated universe.
    """
    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _FailingTicker())

    with pytest.raises(ValueError, match="No data could be loaded for any"):
        load_yfinance_multiple(["SPY", "QQQ"], period="1mo")


def test_partial_multi_symbol_load_is_recorded_not_hidden(monkeypatch) -> None:
    """A truncated universe must be discoverable, since it silently changes results."""

    class _OneGoodTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, *args, **kwargs):
            if self.symbol != "SPY":
                raise RuntimeError("network down")
            frame = _sample_symbol_frame(self.symbol).drop(columns=["symbol"])
            frame.columns = ["Open", "High", "Low", "Close", "Volume"]
            return frame

    monkeypatch.setattr("photontest.data.yf.Ticker", _OneGoodTicker)

    with pytest.warns(UserWarning, match="Failed to load data for 1 symbol"):
        combined = load_yfinance_multiple(["SPY", "NOPE"], period="1mo")

    assert combined.attrs["symbols_requested"] == ["SPY", "NOPE"]
    assert combined.attrs["symbols_fetched"] == ["SPY"]
    assert combined.attrs["symbols_failed"] == ["NOPE"]
    # Going on with the others would change rankings and trades, so the list form of load_yfinance stops.
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="no prices for NOPE"):
        load_yfinance(["SPY", "NOPE"], period="1mo")


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"start": "2024-01-01"}, {"start": "2024-01-01", "end": None, "period": None}),
        # yfinance would give an end alone only the month before it
        ({"end": "2024-01-04"}, {"start": "1900-01-01", "end": "2024-01-04", "period": None}),
        ({"start": "2024-01-01", "end": "2024-01-04"},
         {"start": "2024-01-01", "end": "2024-01-04", "period": None}),
        ({}, {"period": "1mo"}),
    ],
)
def test_one_date_bound_is_passed_and_period_is_used_only_without_bounds(
    monkeypatch, bounds, expected
) -> None:
    calls = []

    class _RecordingTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, **kwargs):
            calls.append(kwargs)
            frame = _sample_symbol_frame(self.symbol).drop(columns=["symbol"])
            frame.columns = ["Open", "High", "Low", "Close", "Volume"]
            return frame

    monkeypatch.setattr("photontest.data.yf.Ticker", _RecordingTicker)

    load_yfinance("SPY", period="1mo", **bounds)
    load_yfinance_multiple(["SPY"], period="1mo", **bounds)

    assert calls == [{**expected, "interval": "1d"}] * 2


def test_both_loaders_declare_the_same_safe_default() -> None:
    """Guard against the two defaults drifting apart again, which is how this arose."""
    import inspect

    single = inspect.signature(load_yfinance).parameters["allow_synthetic"].default
    multi = inspect.signature(load_yfinance_multiple).parameters["allow_synthetic"].default
    assert single is False, "load_yfinance must fail closed by default"
    assert multi is False, "load_yfinance_multiple must fail closed by default"


def test_load_yfinance_can_use_synthetic_fallback_when_explicitly_enabled(monkeypatch) -> None:
    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _FailingTicker())

    df = load_yfinance("SPY", period="1mo", allow_synthetic=True)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert set(["symbol", "O", "H", "L", "C", "V"]).issubset(df.columns)
    assert (df["symbol"] == "SPY").all()
    assert len(df) > 0


def test_synthetic_yfinance_fallback_is_cross_process_deterministic() -> None:
    code = (
        "from photontest.data import _synthetic_series_for_yf; "
        "print(_synthetic_series_for_yf('SPY', period='1mo').to_csv())"
    )
    outputs = []
    for seed in ("1", "2"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        outputs.append(
            subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        )
    assert outputs[0] == outputs[1]


def test_unmarked_yfinance_fixture_exercises_provider_normalization() -> None:
    import photontest.data as data_module

    provider_frame = data_module.yf.Ticker("SPY").history(period="1mo")
    assert list(provider_frame.index.names) == ["Date"]
    assert {"Open", "High", "Low", "Close", "Volume"}.issubset(
        provider_frame.columns
    )
    assert not {"symbol", "O", "H", "L", "C", "V"}.intersection(
        provider_frame.columns
    )

    df = load_yfinance("SPY", period="1mo", allow_synthetic=False)
    assert list(df.index.names) == ["Date"]
    assert df.index.max() == pd.Timestamp("2024-12-31")
    assert {"symbol", "O", "H", "L", "C", "V"}.issubset(df.columns)
    assert not {"Open", "High", "Low", "Close", "Volume"}.intersection(df.columns)
    assert (df["symbol"] == "SPY").all()


def test_load_yfinance_multiple_warns_and_records_failed_symbols(monkeypatch) -> None:
    def fake_load(symbol: str, **kwargs):
        if symbol == "BAD":
            raise ValueError("network down")
        return _sample_symbol_frame(symbol)

    monkeypatch.setattr("photontest.data.load_yfinance", fake_load)

    with pytest.warns(UserWarning, match="BAD"):
        df = load_yfinance_multiple(["SPY", "BAD"], period="1mo")

    assert isinstance(df.index, pd.MultiIndex)
    assert df.attrs["symbols_requested"] == ["SPY", "BAD"]
    assert df.attrs["symbols_fetched"] == ["SPY"]
    assert df.attrs["symbols_failed"] == ["BAD"]


def test_load_yfinance_multiple_total_failure_lists_failed_symbols(monkeypatch) -> None:
    def fake_load(symbol: str, **kwargs):
        raise ValueError(f"failed: {symbol}")

    monkeypatch.setattr("photontest.data.load_yfinance", fake_load)

    with pytest.raises(ValueError, match=r"failed symbols: \['SPY', 'QQQ'\]"):
        load_yfinance_multiple(["SPY", "QQQ"], period="1mo")


class _BadBarTicker:
    """Yahoo history with one bar whose close is above its high and one whose open is below its low."""

    def history(self, *args, **kwargs):
        dates = pd.date_range("2024-01-02", periods=4, freq="B")
        return pd.DataFrame(
            {
                "Open": [100.0, 101.0, 99.0, 102.0],
                "High": [101.0, 101.5, 100.0, 103.0],
                "Low": [99.5, 100.5, 99.2, 101.5],
                "Close": [100.5, 101.6, 99.8, 102.5],
                "Volume": [10, 20, 30, 40],
            },
            index=pd.DatetimeIndex(dates, name="Date"),
        )


def test_load_yfinance_widens_a_few_bad_bars_with_a_warning(monkeypatch) -> None:
    """A few Yahoo bars outside their own high-low range must not reject the whole download (owner 2026-12-18)."""
    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _BadBarTicker())

    with pytest.warns(UserWarning, match=r"load_yfinance\(SPY\): 2 Yahoo bar\(s\).*2024-01-03.*2024-01-04"):
        df = load_yfinance("SPY", start="2024-01-01", end="2024-01-10")

    assert len(df) == 4
    assert (df["H"] >= df[["O", "C"]].max(axis=1)).all() and (df["L"] <= df[["O", "C"]].min(axis=1)).all()
    assert df.loc["2024-01-03", "H"] == 101.6 and df.loc["2024-01-03", "L"] == 100.5
    assert df.loc["2024-01-04", "L"] == 99.0 and df.loc["2024-01-04", "H"] == 100.0
    # Open and close are never changed; clean bars are untouched.
    assert df["O"].tolist() == [100.0, 101.0, 99.0, 102.0]
    assert df["C"].tolist() == [100.5, 101.6, 99.8, 102.5]
    assert df.loc["2024-01-02", "H"] == 101.0 and df.loc["2024-01-05", "L"] == 101.5


def test_load_yfinance_still_rejects_non_positive_prices(monkeypatch) -> None:
    class _ZeroTicker(_BadBarTicker):
        def history(self, *args, **kwargs):
            frame = super().history()
            frame.loc[frame.index[1], "Open"] = 0.0
            return frame

    monkeypatch.setattr("photontest.data.yf.Ticker", lambda symbol: _ZeroTicker())
    with pytest.raises(ValueError, match="positive prices"):
        load_yfinance("SPY", start="2024-01-01", end="2024-01-10")


def test_todays_unfinished_bar_is_no_daily_bar(monkeypatch) -> None:
    import photontest.data as data_module

    days = pd.DatetimeIndex(["2024-03-13", "2024-03-14", "2024-03-15"], tz="America/New_York", name="Date")

    class _Ticker:
        def __init__(self, symbol): pass

        def history(self, **kwargs):
            return pd.DataFrame({name: 10.0 for name in ("Open", "High", "Low", "Close", "Volume")}, index=days)

    monkeypatch.setattr("photontest.data.yf.Ticker", _Ticker)
    for now, last in (("2024-03-15 14:00", 14), ("2024-03-15 21:00", 15)):  # 10:00 and 17:00 in New York
        monkeypatch.setattr(data_module, "_utc_now", lambda now=now: pd.Timestamp(now, tz="UTC"))
        assert load_yfinance("SPY").index.max().day == last
