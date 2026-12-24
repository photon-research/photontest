"""Wave 8 review R6/R8: intraday bars on a declared calendar belong to the session whose trading
window holds them, and the scheduled session length needs no bar label.

R6: an overnight venue labels a session by its trading date. CME_Equity's January 7 session opens at
2025-01-06 23:00Z, so a start-labelled 23:00Z bar is the session's first bar, not a bar after January
6's close (it used to take SessionId 20250106 and BarsLeft 0).
R8: without ``bar_label`` the scheduled count (DateBars, 7 on a normal XNYS session) is still known;
only fields that need the bar's slot (BarsLeft, EndOfDay and the period ends) stay unplaceable.

Engine controls run the Python loop (bar_core='off') and the Numba core (bar_core='auto', asserting
core_path == 'core'); the Rust glue builds the same calendar leaves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.bar_context import build_bar_context_vectors, refuse_unplaceable_calendar_reads
from photontest.engine.run import run_backtest

OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest",
           "selector_mode": "realtest", "rt_source_lifecycle": True, "liquidate_on_end": True,
           "qty_round_step": 1.0}
# CME_Equity in January 2025: 23:00Z open, 21:15-21:30Z halt, 22:00Z close. One hour slots:
# 23 in the main window (22h15m, the last one shortened) plus 1 after the halt.
CME_SLOTS = 24
CME_EVENING = pd.date_range("2025-01-06 20:00", "2025-01-07 02:00", freq="1h", tz="UTC")


def test_overnight_session_owns_its_evening_bars():
    ctx = build_bar_context_vectors(CME_EVENING, timeframe="1h", calendar="CME_Equity", bar_label="start")
    at = {t.strftime("%d %H"): i for i, t in enumerate(CME_EVENING)}
    assert ctx["SessionId"].tolist() == [20250106] * 3 + [20250107] * 4
    assert ctx["SessionBarNum"][at["06 23"]] == 1
    assert ctx["DateBars"][at["06 23"]] == CME_SLOTS
    assert ctx["BarsLeft"][at["06 23"]:].tolist() == [CME_SLOTS - 1, CME_SLOTS - 2, CME_SLOTS - 3, CME_SLOTS - 4]
    assert ctx["EndOfDay"][at["06 23"]:].tolist() == [0.0] * 4


def test_overnight_session_end_labels():
    # The bar ending 2025-01-07 00:00Z covers 23:00-00:00, the January 7 session's first hour.
    ends = CME_EVENING + pd.Timedelta(hours=1)
    ctx = build_bar_context_vectors(ends, timeframe="1h", calendar="CME_Equity", bar_label="end")
    first = int(ends.get_loc(pd.Timestamp("2025-01-07 00:00", tz="UTC")))
    assert ctx["SessionId"][first - 1] == 20250106 and ctx["SessionId"][first] == 20250107
    assert ctx["BarsLeft"][first] == CME_SLOTS - 1


def test_window_ownership_keeps_regular_hours_calendars():
    """XNYS start and end labels: every bar's session is its date, as before."""
    days = pd.bdate_range("2025-01-27", "2025-01-31")
    starts = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 60 * h) for d in days for h in range(7)])
    for label, stamps in (("start", starts), ("end", starts + pd.Timedelta(hours=1))):
        ctx = build_bar_context_vectors(stamps, timeframe="1h", calendar="XNYS", bar_label=label)
        assert ctx["SessionId"].tolist() == stamps.strftime("%Y%m%d").astype(int).tolist()
        assert ctx["SessionBarNum"].tolist() == list(range(1, 8)) * 5


XNYS_HOURS = pd.date_range("2025-01-06 09:30", periods=7, freq="60min")


def test_scheduled_session_length_needs_no_bar_label():
    ctx = build_bar_context_vectors(XNYS_HOURS, timeframe="1h", calendar="XNYS")
    assert ctx["DateBars"].tolist() == [7.0] * 7
    refuse_unplaceable_calendar_reads(ctx, {"DateBars"})
    for name in ("BarsLeft", "EndOfDay", "EndOfWeek"):
        assert np.isnan(ctx[name]).all()
        with pytest.raises(ValueError, match="bar_label"):
            refuse_unplaceable_calendar_reads(ctx, {name})


def test_unlabelled_bar_on_an_overnight_session_boundary_stays_unplaceable():
    """23:00Z opens January 7 (start label) or closes the halt hour after January 6 (end label)."""
    ctx = build_bar_context_vectors(CME_EVENING, timeframe="1h", calendar="CME_Equity")
    at = {t.strftime("%d %H"): i for i, t in enumerate(CME_EVENING)}
    assert np.isnan(ctx["DateBars"][at["06 23"]])
    assert ctx["DateBars"][at["07 00"]] == CME_SLOTS
    assert ctx["SessionId"][at["07 00"]] == 20250107
    with pytest.raises(ValueError, match="bar_label"):
        refuse_unplaceable_calendar_reads(ctx, {"DateBars"})


def _frame(stamps, bar_label) -> pd.DataFrame:
    price = 100.0 + np.arange(len(stamps)) / 100
    frame = pd.DataFrame({"O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6},
                         index=pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1h")
    if bar_label:
        frame.attrs["bar_label"] = bar_label
    return frame


def _entries(strategy, frame, options, bar_core, monkeypatch):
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
    result = [result] if isinstance(result, dict) else result
    return sorted(pd.Timestamp(item["bar_dates"][int(t["entry_date"])])
                  for item in result if item["strategy_name"] != "PORTFOLIO" for t in item["trades"])


CME_TWO_DAYS = pd.date_range("2025-01-06 18:00", "2025-01-07 06:00", freq="1h", tz="UTC")


def _first_bar_strategy(setup: str) -> AdvancedStrategy:
    return AdvancedStrategy(name="first", side="long", entry_setup=setup, entry_time="this_close",
                            exit_rule="BarsHeld >= 1", exit_time="this_close", qty_type="shares",
                            quantity=10, max_positions=1)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_engine_enters_on_the_overnight_session_first_bar(bar_core, monkeypatch):
    strategy = _first_bar_strategy(f"BarsLeft == {CME_SLOTS - 1} and SessionBarNum == 1")
    entries = _entries(strategy, _frame(CME_TWO_DAYS, "start"), {"timeframe": "1h", "calendar": "CME_Equity"},
                       bar_core, monkeypatch)
    assert entries == [pd.Timestamp("2025-01-06 23:00", tz="UTC")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_engine_reads_date_bars_without_a_bar_label(bar_core, monkeypatch):
    stamps = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{d:02d} 09:30") + pd.Timedelta(hours=h)
                               for d in (6, 7) for h in range(7)])
    strategy = _first_bar_strategy("DateBars == 7 and BarTime == 1230")
    entries = _entries(strategy, _frame(stamps, None), {"timeframe": "1h", "calendar": "XNYS"}, bar_core,
                       monkeypatch)
    assert entries == [pd.Timestamp("2025-01-06 12:30"), pd.Timestamp("2025-01-07 12:30")]


def test_engine_still_refuses_a_slot_read_without_a_bar_label():
    stamps = pd.date_range("2025-01-06 09:30", periods=7, freq="60min")
    with pytest.raises(ValueError, match="bar_label"):
        run_backtest([_first_bar_strategy("BarsLeft == 0")], _frame(stamps, None),
                     options={**OPTIONS, "timeframe": "1h", "calendar": "XNYS"}, initial_capital=100_000.0)


@pytest.mark.parametrize("case", ["overnight", "unlabelled"])
def test_rust_core_reads_the_same_window_sessions(case):
    """A declared calendar runs on the Rust core: its calendar leaves come from build_bar_context_vectors."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    if case == "overnight":
        frame = _frame(CME_TWO_DAYS, "start")
        strategy = _first_bar_strategy(f"BarsLeft == {CME_SLOTS - 1} and SessionBarNum == 1")
        options = {"timeframe": "1h", "calendar": "CME_Equity"}
    else:
        stamps = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{d:02d} 09:30") + pd.Timedelta(hours=h)
                                   for d in (6, 7) for h in range(7)], tz="UTC")
        frame = _frame(stamps, None)
        strategy = _first_bar_strategy("DateBars == 7 and BarTime == 730")  # 12:30 UTC, on the calendar's clock
        options = {"timeframe": "1h", "calendar": "XNYS"}
    candidate = run_backtest([strategy], frame, 100_000.0, {**OPTIONS, **options, "core": "rust"})
    reference = run_backtest([strategy], frame, 100_000.0, {**OPTIONS, **options, "core": "python"})
    items = candidate if isinstance(candidate, list) else [candidate]
    references = reference if isinstance(reference, list) else [reference]
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in items)
    assert compare_results(reference, candidate, kind="case").passed
    assert [row.get("build_warning_details", []) for row in items] == [
        row.get("build_warning_details", []) for row in references]
    trades = [t for row in references if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]
    assert len(trades) >= 1


def test_rust_core_refuses_a_slot_read_without_a_bar_label_as_python_does():
    pytest.importorskip("photon_rust_core")
    stamps = pd.date_range("2025-01-06 09:30", periods=7, freq="60min")
    with pytest.raises(ValueError, match="bar_label"):
        run_backtest([_first_bar_strategy("BarsLeft == 0")], _frame(stamps, None),
                     options={**OPTIONS, "timeframe": "1h", "calendar": "XNYS", "core": "rust"},
                     initial_capital=100_000.0)
