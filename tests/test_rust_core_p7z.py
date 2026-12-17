"""P7-Z: entry order prices' Highest/Lowest windows on the scheduled clock path, strictly against Python.

Since 1h (native wave_d/h1_mask_clock*) [PY] holds an EntryLimit/EntryStop price only by its own unavailable value,
on every path and clock, as RealTest does: with available bars the level arms after the first bar; with strict windows
the indicator is NaN until its window on its own clock. The old full-lookback mask (counted in base bars) is an
opt-in Photon extension the glue refuses, and the glue sends the core no lookbacks, so these runs stay on Rust equal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

OPTIONS = dict(timeframe="1h", bar_label="start", time_index_guard="off", allocator_mode="realtest",
               selector_mode="realtest", liquidate_on_end=True, qty_round_step=0, market="crypto",
               rt_execution_warmup=False)
START = pd.Timestamp(2025, 1, 6)
LISTING = START + pd.Timedelta(hours=77)  # CCC lists on row 77


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(listing=LISTING, days=8):
    rng = np.random.default_rng(3)
    rows = []
    for symbol in ("AAA", "BBB", "CCC"):
        price = 100.
        for day in range(days):
            for hour in range(24):
                price *= float(np.exp(rng.normal(0, .01)))
                stamp = START + pd.Timedelta(days=day, hours=hour)
                if symbol == "CCC" and stamp < listing:
                    continue
                rows.append({"date": stamp, "symbol": symbol, "O": price * .999, "H": price * 1.01,
                             "L": price * .99, "C": price, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _build(daily=True, **hourly):
    spec = dict(name="h", side="long", entry_setup="True", setup_score="C", exit_rule="BarsHeld >= 1",
                entry_stop="HHV(H, 30) * 0.5", exit_time="next_open", max_positions=3, qty_type="percent",
                quantity=.1)
    spec.update(hourly)
    beside = dict(name="d", side="long", decision_timeframe="1d", entry_setup="C > O", setup_score="C",
                  exit_rule="BarsHeld >= 1", entry_time="next_open", max_positions=1, qty_type="percent", quantity=.1)
    return lambda: [AdvancedStrategy(**spec)] + ([AdvancedStrategy(**beside)] if daily else [])


def _first_entry(rows, symbol="CCC"):
    stamps = [t.get("entry_timestamp") or t.get("entry_date") for row in rows for t in row["trades"]
              if row["strategy_name"] == "h" and t["symbol"] == symbol]
    # a run without a strategy clock reports grid rows
    stamps = [START + pd.Timedelta(hours=int(s)) if isinstance(s, (int, np.integer)) else pd.Timestamp(s)
              for s in stamps]
    return min(stamps) if stamps else None


def _strict(build, frame, options, base=OPTIONS, rust_only=()):
    options = {**base, **options}
    reference = _rows(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=[*case1, *rust_only])
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference


# The reported case and each family and clock: the level arms after the first bar (available bars) on both cores.

@pytest.mark.parametrize("available,listing,hourly,first", [
    # An hourly strategy beside a daily one, during a new listing's first hours.
    (True, LISTING, {}, LISTING + pd.Timedelta(hours=1)),
    # EntryLimit with LLV
    (True, LISTING, {"entry_stop": None, "entry_limit": "LLV(L, 30) * 2"}, LISTING + pd.Timedelta(hours=1)),
    # the data start (warm-up) rather than a late listing
    (True, START, {"entry_stop": "Highest(H, 30) * 0.5"}, START + pd.Timedelta(hours=1)),
    # a full-window indicator whose NaN the price formula drops
    (False, START, {"entry_stop": "max(Highest(H, 30) * 0.5, C * 0.5)"}, START + pd.Timedelta(hours=1)),
], ids=["late_listing_hhv_stop", "llv_limit", "data_start", "full_window_absorbed"])
def test_test_clock_strategy_beside_a_daily_one_runs_on_rust(available, listing, hourly, first):
    reference = _strict(_build(**hourly), _frame(listing), {"use_available_bars": available})
    assert _first_entry(reference) == first


def test_daily_clock_strategy_on_hourly_bars_runs_on_rust():
    # the Daily strategy itself arms Highest(H, 30) with its first complete day (native D12)
    build = _build(daily=False, decision_timeframe="1d", entry_stop="Highest(H, 30) * 0.5", entry_time=None)
    reference = _strict(build, _frame(START), {"use_available_bars": True})
    assert _first_entry(reference) == START + pd.Timedelta(days=1)


@pytest.mark.parametrize("daily", [True, False])
def test_full_window_level_after_a_late_listing_runs_on_rust(daily):
    # The price level is NaN until the window has enough bars.
    reference = _strict(_build(daily=daily), _frame(), {"use_available_bars": False})
    assert _first_entry(reference) == LISTING + pd.Timedelta(hours=30)


def test_available_bars_without_a_strategy_clock_run_on_rust():
    reference = _strict(_build(daily=False), _frame(), {"use_available_bars": True})
    assert _first_entry(reference) == LISTING + pd.Timedelta(hours=1)


def test_setups_after_the_lookback_run_on_rust():
    reference = _strict(_build(entry_setup="BarNum > 40"), _frame(), {"use_available_bars": True})
    assert _first_entry(reference) is not None


# ---------------------------------------------------------------- P7-Z2: a Daily NextOpen fill on its day's decision row

def _rth_frame(wednesday_hours):
    """Hourly 10:00-16:00 bars (bar_label end, 7 per session) for 2025-01-06..10; BBB has only `wednesday_hours`
    on Wednesday 01-08."""
    rng = np.random.default_rng(5)
    rows = []
    for symbol in ("AAA", "BBB"):
        price = 50.
        for day in range(6, 11):
            for hour in range(10, 17):
                price *= float(np.exp(rng.normal(0, .01)))
                if symbol == "BBB" and day == 8 and hour not in wednesday_hours:
                    continue
                rows.append({"date": pd.Timestamp(2025, 1, day, hour), "symbol": symbol, "O": price * .999,
                             "H": price * 1.01, "L": price * .99, "C": price, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


RTH = dict(timeframe="1h", bar_label="end", time_index_guard="off", allocator_mode="realtest",
           selector_mode="realtest", liquidate_on_end=True, qty_round_step=0, bars_per_session=7)


def _daily_next_open(entry_time, exit_rule="BarsHeld >= 1"):
    return lambda: [AdvancedStrategy(name="d", side="long", decision_timeframe="1d", entry_setup="DayOfWeek == 2",
                                     exit_rule=exit_rule, entry_time=entry_time, qty_type="percent",
                                     quantity=.3, max_positions=2)]


@pytest.mark.parametrize("wednesday_hours", [{16}, {15, 16}, {12, 16}], ids=["decision_row", "before_it", "earlier"])
@pytest.mark.parametrize("entry_time", ["next_open", None])
def test_daily_next_open_fill_holds_its_days_bar(wednesday_hours, entry_time):
    # Tuesday's decision fills BBB at its first Wednesday bar. Filled on Wednesday's decision (last) row, the
    # position held BBB's Wednesday Daily bar from its open, as a fill at an earlier Wednesday bar does: [PY]
    # _entry_bars_held seeds BarsHeld 1 there, so BarsHeld >= 1 exits at Thursday's open in every shape.
    # The trade's Bars is read during its exit row as well (RUST_CORE_SEMANTICS 4.3 "Read during a row"): 1, the
    # Wednesday close, in every shape on Rust; [PY] reports 0 for the decision-row fill though its rule read 1.
    rust_only = [_bbb_bars(1)] if wednesday_hours == {16} else []
    reference = _strict(_daily_next_open(entry_time), _rth_frame(wednesday_hours), {}, RTH, rust_only=rust_only)
    trade = next(t for row in reference for t in row["trades"] if row["strategy_name"] == "d" and t["symbol"] == "BBB")
    assert pd.Timestamp(trade["exit_timestamp"]).day == 9


def _bbb_bars(bars):
    # Rust-only hand value: BBB's Wednesday 16:00 (decision-row) fill held that close and each later one
    return ExpectedDifference(candidate_values={"bars_held": bars}, predicate=lambda piece: (
        piece["strategy"] == "d" and piece["symbol"] == "BBB" and piece["entry_date"] == 20))


def test_daily_next_open_fill_on_the_decision_row_reads_bars_held_in_later_exits():
    # `BarsHeld >= 2` exits at Friday's open on both cores; the trade's Bars is 2 (Wednesday, Thursday) on Rust
    _strict(_daily_next_open("next_open", "BarsHeld >= 2"), _rth_frame({16}), {}, RTH, rust_only=[_bbb_bars(2)])
