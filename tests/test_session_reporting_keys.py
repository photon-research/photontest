"""Wave H: reporting groups intraday results by the engine's session id, not the civil date.

An overnight venue labels a session by its trading date (wave 8 R6). CME_Equity's January 8
session opens at 2025-01-07 23:00Z and closes at 2025-01-08 22:00Z, so a civil-date split put one
session's P&L on two daily rows and closed every "day" one bar into the next session. Result
session labels (daily metrics, daily equity rows, Desk daily closes), the daily P&L attribution
rows, the daily() roll-up and the weekend annualization rule now use the engine's key. Sessions
that end at midnight (XNYS, plain UTC days) keep their civil-date output.

Engine controls run the Python loop (bar_core='off') and the Numba core (bar_core='auto',
asserting core_path == 'core'); result labels also on the Rust core.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.bar_context import compute_session_ids
from photontest.engine.run import run_backtest
from photontest.metrics.calculator import calendar_periods_per_year
from photontest.metrics.intraday_aggregation import aggregate_results_to_daily

OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest",
           "selector_mode": "realtest", "rt_source_lifecycle": True, "liquidate_on_end": True,
           "qty_round_step": 1.0, "timeframe": "1h"}
# CME_Equity, January 2025: sessions Jan 14, 15, 16 (23:00Z the evening before to 22:00Z, closed 22-23Z).
# Not the week of Jan 9 2025: newer pandas_market_calendars close CME_Equity that day (national day of mourning).
CME_HOURS = pd.date_range("2025-01-13 23:00", "2025-01-16 21:00", freq="1h", tz="UTC")
CME_HOURS = CME_HOURS[CME_HOURS.hour != 22]
CME_SESSIONS = [20250114, 20250115, 20250116]
XNYS_HOURS = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{d:02d} 09:30") + pd.Timedelta(hours=h)
                               for d in (6, 7, 8) for h in range(7)])


def _frame(stamps) -> pd.DataFrame:
    price = 100.0 + np.arange(len(stamps))
    frame = pd.DataFrame({"O": price, "H": price + 1, "L": price - 1, "C": price, "V": 1e6},
                         index=pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"]))
    # The bar edge is declared on the data only, as a loader does.
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _strategy(setup: str = "True", exit_rule: str = "False") -> AdvancedStrategy:
    return AdvancedStrategy(name="s", side="long", entry_setup=setup, entry_time="this_close",
                            exit_rule=exit_rule, exit_time="this_close", qty_type="shares", quantity=10,
                            max_positions=1)


def _run(strategy, frame, options, bar_core, monkeypatch):
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest([strategy], frame, options={**OPTIONS, **options}, initial_capital=100_000.0)
    monkeypatch.setattr(run_module, "run_simulation", real)
    assert paths == (["core"] if bar_core == "auto" else [None])
    rows = result if isinstance(result, list) else [result]
    return next(row for row in rows if row["strategy_name"] != "PORTFOLIO")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_overnight_session_reports_one_daily_row(bar_core, monkeypatch):
    row = _run(_strategy(), _frame(CME_HOURS), {"calendar": "CME_Equity", "include_pnl_attribution": True},
               bar_core, monkeypatch)
    assert row["session_labels"][0] == 20250114  # 2025-01-13 23:00Z opens the January 14 session
    assert sorted(set(row["session_labels"])) == CME_SESSIONS
    daily = aggregate_results_to_daily(row)
    assert daily["daily_dates"] == CME_SESSIONS
    # Each daily row is the session's close (its 21:00Z bar), not the next session's first bar.
    closes = [int(np.flatnonzero(CME_HOURS == pd.Timestamp(f"2025-01-{d} 21:00", tz="UTC"))[0]) for d in (14, 15, 16)]
    assert daily["equity_curve"] == [row["equity_curve"][i] for i in closes]
    by_day = row["pnl_attribution"]["daily_by_symbol"]
    assert by_day["dates"] == ["2025-01-14", "2025-01-15", "2025-01-16"]
    # Long 10 shares from the first bar's close, +1 per bar: 22 bars in the first session, then 23 each.
    assert by_day["pnl"]["AAA"] == [220.0, 230.0, 230.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_midnight_sessions_keep_their_civil_dates(bar_core, monkeypatch):
    row = _run(_strategy(), _frame(XNYS_HOURS), {"calendar": "XNYS", "include_pnl_attribution": True},
               bar_core, monkeypatch)
    civil = compute_session_ids(XNYS_HOURS).tolist()
    assert row["session_labels"] == civil
    assert aggregate_results_to_daily(row)["daily_dates"] == sorted(set(civil))
    assert row["pnl_attribution"]["daily_by_symbol"]["dates"] == ["2025-01-06", "2025-01-07", "2025-01-08"]
    assert row["session_policy"] == {"kind": "calendar_day", "market": "equity", "timezone": "naive",
                                     "boundary_time": "00:00"}


def test_engine_session_ids_without_a_calendar_are_the_boundary_dates():
    from photontest.bar_context import engine_session_ids

    stamps = pd.date_range("2025-01-06 00:00", periods=72, freq="1h", tz="UTC")
    for boundary in (None, "17:00"):
        assert engine_session_ids(stamps, boundary, timeframe="1h", bar_label="start").tolist() == \
            compute_session_ids(stamps, boundary).tolist()


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_daily_rollup_reads_the_previous_overnight_session(bar_core, monkeypatch):
    # daily(C, 1) on the January 15 session's first bar (2025-01-14 23:00Z) is the January 14
    # session's close, 122 (its 21:00Z bar). The civil roll-up read 100, the lone 2025-01-13
    # 23:00Z bar, until 00:00Z, and then 123, the January 15 session's own first bar.
    row = _run(_strategy("daily(C, 1) > 120", "BarsHeld >= 1"), _frame(CME_HOURS),
               {"calendar": "CME_Equity"}, bar_core, monkeypatch)
    first = row["trades"][0]
    assert pd.Timestamp(row["bar_dates"][int(first["entry_date"])]) == pd.Timestamp("2025-01-14 23:00", tz="UTC")


def test_overnight_weekend_open_annualizes_as_a_trading_week():
    # CME opens on Sunday evening for Monday's session: no weekend sessions, 252 periods.
    from photontest.bar_context import engine_session_ids

    stamps = pd.date_range("2025-01-05 23:00", "2025-01-31 21:00", freq="1h", tz="UTC")
    day, hour = stamps.day_of_week, stamps.hour
    trading = stamps[(hour != 22) & (day != 5) & ~((day == 6) & (hour < 23)) & ~((day == 4) & (hour > 22))]
    labels = engine_session_ids(trading, calendar="CME_Equity", timeframe="1h", bar_label="start")
    assert not (pd.to_datetime(pd.unique(labels).astype(str)).day_of_week >= 5).any()
    assert calendar_periods_per_year(list(trading), 252) == 252  # Sunday evenings alone are not 24/7
    assert calendar_periods_per_year(list(trading), 252, labels) == 252
    # Midnight sessions and 24/7 data are unchanged.
    crypto = pd.date_range("2025-01-01", periods=24 * 28, freq="1h", tz="UTC")
    assert calendar_periods_per_year(list(crypto), 252, compute_session_ids(crypto)) == 365
    assert calendar_periods_per_year(list(XNYS_HOURS), 252, compute_session_ids(XNYS_HOURS)) == 252


def test_rust_core_labels_overnight_sessions_like_python():
    pytest.importorskip("photon_rust_core")
    frame, options = _frame(CME_HOURS), {**OPTIONS, "calendar": "CME_Equity"}
    rust = run_backtest([_strategy()], frame, 100_000.0, {**options, "core": "rust"})
    python = run_backtest([_strategy()], frame, 100_000.0, {**options, "core": "python"})
    rust, python = (rows if isinstance(rows, list) else [rows] for rows in (rust, python))
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rust)
    for candidate, reference in zip(rust, python, strict=True):
        assert candidate["session_labels"] == reference["session_labels"]
        assert sorted(set(candidate["session_labels"])) == CME_SESSIONS
