"""Q13: data that ends in a flat zero-volume run gets a coverage warning (no valuation change)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.data_validation import flat_zero_volume_tail
import photontest.engine.run as run_module


def _frame(flat_tail: int):
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for i, date in enumerate(dates):
        rows.append((date, "AAA", 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 1e6))
        if i < len(dates) - flat_tail:
            rows.append((date, "DEAD", 50.0 + i, 52.0 + i, 49.0 + i, 51.0 + i, 1e5))
        else:  # vendor padding after a delisting: flat at the last price, no volume
            last = 51.0 + (len(dates) - flat_tail - 1)
            rows.append((date, "DEAD", last, last, last, last, 0.0))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def _run(frame, bar_core, monkeypatch):
    states = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        states.append(real(portfolio, **kwargs))
        return states[-1]

    monkeypatch.setattr(run_module, "run_simulation", capture)
    strategy = AdvancedStrategy(name="hold", side="long", entry_setup="C > 0", exit_rule="False",
                                qty_type="shares", quantity=1, max_positions=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_module.run_backtest(strategy, frame, 100_000, {"bar_core": bar_core})
    assert states[0].core_path == ("core" if bar_core == "auto" else None)
    events = [e for e in result.get("warning_events") or [] if e.get("handler") == "flat_zero_volume_tail"]
    return result, events, [str(w.message) for w in caught]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_flat_zero_volume_tail_is_reported_with_dates(bar_core, monkeypatch):
    result, events, messages = _run(_frame(flat_tail=3), bar_core, monkeypatch)
    assert [e["symbol"] for e in events] == ["DEAD"]
    assert events[0]["exception_type"] == "DataCoverageWarning"
    assert "3 flat zero-volume bars from 2024-01-09" in events[0]["message"]
    assert "to 2024-01-11" in events[0]["message"]
    assert any("DEAD: data ends in 3 flat zero-volume bars" in m for m in messages)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_warning_changes_no_results(bar_core, monkeypatch):
    flagged, events, _ = _run(_frame(flat_tail=3), bar_core, monkeypatch)
    assert events
    # Same frame with nonzero volume on the tail: identical trades and equity, no warning.
    frame = _frame(flat_tail=3)
    frame.loc[frame["V"] == 0, "V"] = 1.0
    clean, clean_events, _ = _run(frame, bar_core, monkeypatch)
    assert not clean_events
    assert flagged["trades"] == clean["trades"]
    np.testing.assert_array_equal(flagged["portfolio_equity_curve"], clean["portfolio_equity_curve"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_single_flat_zero_volume_bar_is_not_flagged(bar_core, monkeypatch):
    _, events, _ = _run(_frame(flat_tail=1), bar_core, monkeypatch)
    assert not events


def test_helper_requires_one_unchanged_price_and_skips_missing_rows():
    nan = np.nan
    c = np.array([10.0, 11.0, 11.0, nan, 11.0])
    v = np.array([5.0, 0.0, 0.0, nan, 0.0])
    assert flat_zero_volume_tail(c, c, c, c, v) == (1, 4, 3)
    c2 = np.array([10.0, 12.0, 11.0, 11.0])
    assert flat_zero_volume_tail(c2, c2, c2, c2, np.array([5.0, 0.0, 0.0, 0.0])) == (2, 3, 2)
    h = c2 + 1  # not flat
    assert flat_zero_volume_tail(c2, h, c2, c2, np.zeros(4)) is None


def test_rust_glue_reports_the_same_warning():
    pytest.importorskip("photon_rust_core")
    strategy = AdvancedStrategy(name="hold", side="long", entry_setup="C > 0", exit_rule="False",
                                qty_type="shares", quantity=1, max_positions=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_module.run_backtest(strategy, _frame(flat_tail=3), 100_000, {"core": "rust"})
    assert result.get("core_path") == "rust" and not result.get("core_fallback")
    events = [e for e in result.get("warning_events") or [] if e.get("handler") == "flat_zero_volume_tail"]
    assert [e["symbol"] for e in events] == ["DEAD"]
    assert "3 flat zero-volume bars from 2024-01-09" in events[0]["message"]
