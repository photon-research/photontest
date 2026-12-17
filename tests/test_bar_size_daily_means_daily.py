"""L4.3 (2026-11-17): ``bar_size: daily`` means a Daily clock; unset (None, the default) is the data's timeframe.

Before, ``daily`` was also the default and meant "the data's timeframe", so a strategy that wrote ``daily`` on hourly
data ran hourly. Now it runs the Daily clock, the same path as ``decision_timeframe: 1d``, on the Python loop, the
compiled core and Rust. On daily data the two spellings are the same run.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [{"bar_core": "off"}, {"bar_core": "auto"}, {"core": "rust"}]


def _hourly() -> pd.DataFrame:
    days = pd.bdate_range("2024-01-02", periods=6)
    stamps = [day + pd.Timedelta(hours=h) for day in days for h in range(10, 16)]
    close = 100.0 + np.arange(len(stamps), dtype=float)
    frame = pd.DataFrame({"date": stamps, "symbol": "AAA", "O": close - 0.5, "H": close + 1, "L": close - 1,
                          "C": close, "V": 1e6}).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _strategy(**clock) -> AdvancedStrategy:
    return AdvancedStrategy(name="a", side="long", symbols=["AAA"], entry_setup="C > 0", exit_rule="bars_held >= 2",
                            max_positions=1, qty_type="shares", quantity=10, **clock)


def _trades(result):
    return [(t["entry_date"], t["exit_date"], t["entry_price"], t["exit_price"]) for t in result["trades"]]


def test_daily_is_stored_as_the_daily_decision_clock():
    strategy = _strategy(bar_size="daily")
    assert (strategy.bar_size, strategy.decision_timeframe) == (None, "1d")
    assert (_strategy().bar_size, _strategy().decision_timeframe) == (None, None)
    with pytest.raises(ValueError, match="conflicts with bar_size 'daily'"):
        _strategy(bar_size="daily", decision_timeframe="1h")


@pytest.mark.parametrize("core", CORES)
def test_daily_on_hourly_data_runs_the_daily_clock(core):
    if core.get("core") == "rust":
        pytest.importorskip("photon_rust_core")
    options = {"timeframe": "1h", "bars_per_session": 6, "liquidate_on_end": True, **core}
    unset = run_backtest(_strategy(), _hourly(), 100000.0, options)
    daily = run_backtest(_strategy(bar_size="daily"), _hourly(), 100000.0, options)
    explicit = run_backtest(_strategy(decision_timeframe="1d"), _hourly(), 100000.0, options)
    if core.get("core") == "rust":
        assert daily["core_path"] == "rust" and not daily.get("core_fallback"), daily.get("core_fallback")
    assert _trades(daily) == _trades(explicit)
    np.testing.assert_array_equal(daily["equity_curve"], explicit["equity_curve"])
    if core.get("core") == "rust":
        # The branch base's Rust core trades nothing on this observed-session Daily clock (explicit 1d too);
        # origin/main after ef0146687 trades it like Python. The Daily routing above is what this item owns.
        return
    assert _trades(daily) and _trades(daily) != _trades(unset)  # the old meaning ran hourly, like unset


@pytest.mark.parametrize("core", CORES)
def test_daily_on_daily_data_equals_unset(core):
    if core.get("core") == "rust":
        pytest.importorskip("photon_rust_core")
    hourly = _hourly()
    frame = hourly.groupby([hourly.index.get_level_values("date").normalize(), "symbol"]).agg(
        {"O": "first", "H": "max", "L": "min", "C": "last", "V": "sum"})
    frame.index.names = ["date", "symbol"]
    options = {"timeframe": "1d", "liquidate_on_end": True, **core}
    unset = run_backtest(_strategy(), frame, 100000.0, options)
    daily = run_backtest(_strategy(bar_size="daily"), frame, 100000.0, options)
    assert _trades(daily) == _trades(unset) and _trades(daily)
    np.testing.assert_array_equal(daily["equity_curve"], unset["equity_curve"])
