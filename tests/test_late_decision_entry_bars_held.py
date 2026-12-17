"""A Daily NextOpen entry carried to the first bar of a day whose row publishes the day before
(D17/Q6 late completion) did not hold that earlier day: it starts at BarsHeld 0.

Day 2 (2024-01-04) misses its tail for every symbol, so its completion is published on day 3's
first bar. B has no bar on day 2, so its entry decided on day 1 fills on that publication row.
Before, the loop and the core seeded BarsHeld 1 there (the row is a decision row) and
`BarsHeld >= 2` exited after one held day; the Rust core already started at 0.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame():
    days = pd.bdate_range("2024-01-02", periods=8)
    dates = [d + pd.Timedelta(hours=h) for d in days for h in (10, 11, 12)]
    rows = []
    for symbol, base in (("A", 50.0), ("B", 20.0)):
        for i, ts in enumerate(dates):
            price = base * (1 - 0.002 * i) * (1.05 if symbol == "B" and i >= 3 else 1.0)  # B's setup: day 1
            rows.append((ts, symbol, price, price * 1.001, price * 0.999, price, 1000.0))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    drop = [(days[2] + pd.Timedelta(hours=12), s) for s in ("A", "B")]
    drop += [(days[2] + pd.Timedelta(hours=h), "B") for h in (10, 11)]
    frame = frame.drop(drop).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _run(shape, monkeypatch, **options):
    import photontest.engine.run as run_module

    real, paths = run_module.run_simulation, []

    def tracked(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", tracked)
    session = {"session": "s"} if shape == "named" else {}
    strategy = AdvancedStrategy(name="s", side="long", decision_timeframe="1d", entry_setup="C > C[1] * 1.01",
                                exit_rule="BarsHeld >= 2", max_positions=2, qty_type="percent", quantity=0.1,
                                entry_time="next_open", **session)
    shape_options = {"named": {"sessions": {"s": "09:00 - 12:00"}}, "declared": {"bars_per_session": 3}}[shape]
    result = run_backtest([strategy], _frame(), 100_000.0, {
        "timeframe": "1h", "bar_label": "end", "time_index_guard": "off", "allocator_mode": "realtest",
        "selector_mode": "realtest", "liquidate_on_end": True, **shape_options, **options})
    row = result[0] if isinstance(result, list) else result
    trades = [(t["symbol"], pd.Timestamp(t["entry_timestamp"]), pd.Timestamp(t["exit_timestamp"])) for t in row["trades"]]
    return trades, paths, row


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("shape", ["named", "declared"])
def test_entry_on_a_late_publication_row_starts_at_bars_held_zero(shape, bar_core, monkeypatch):
    trades, paths, _ = _run(shape, monkeypatch, bar_core=bar_core)
    assert paths == (["core"] if bar_core == "auto" else [None])
    # Entered at day 3's first bar (1/5 09:00 open); held 1/5 and 1/8, so it exits at the 1/9 open
    # (before the fix: at the 1/8 open, after one held day).
    naive = [(symbol, *(ts.tz_localize(None) if ts.tzinfo else ts for ts in stamps))
             for symbol, *stamps in trades]
    assert naive == [("B", pd.Timestamp("2024-01-05 09:00"), pd.Timestamp("2024-01-09 09:00"))]


@pytest.mark.parametrize("shape", ["named", "declared"])
def test_rust_matches_python_on_a_late_publication_row_entry(shape, monkeypatch):
    from photontest.engine.rust.compare import compare_results

    _, _, reference = _run(shape, monkeypatch)
    _, _, candidate = _run(shape, monkeypatch, core="rust")
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
