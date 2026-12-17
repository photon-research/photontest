"""A Daily strategy's market entry waits for the next hour when its own hour was never sent.

``missed_open_rows`` (engine.step_inputs) already keeps a decided market EXIT pending for the next
open that is not named. ``missed_entry_rows`` plus ``missed_entry_window_rows`` give a decided
market ENTRY the same treatment from its OWN input - only bars proved to have had nothing sent -
bounded three ways (DECISIONS 318/319/320): opt-in (0 = off, the default), a Daily
strategy inside an intraday book only, at most that many rows, and never past the decision's own
day - there is no next-day entry.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from tests.engine_corpus import _hourly_options

HOURS = 4           # bars a day
SIGNAL_DAY = 1      # the Daily strategy's setup is true on this day, so day 2's first hour enters
DAYS = 4


def _frame():
    """Hourly bars over four days; the open of row r is 100 + r, so a fill names its own row."""
    stamps = pd.DatetimeIndex([pd.Timestamp("2024-01-02 10:00") + pd.Timedelta(days=day, hours=hour)
                               for day in range(DAYS) for hour in range(HOURS)])
    frame = pd.DataFrame(index=pd.MultiIndex.from_product([stamps, ["AAA"]], names=["date", "symbol"]))
    frame["O"] = [100. + row for row in range(len(stamps))]
    frame["C"], frame["H"], frame["L"] = frame["O"] + .25, frame["O"] + 1., frame["O"] - 1.
    frame["V"] = 10_000.
    frame["go"] = [1. if row // HOURS == SIGNAL_DAY else 0. for row in range(len(stamps))]
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame, stamps


def _strategy(**fields):
    return AdvancedStrategy(name="hold", side="long", entry_setup="go > 0", exit_rule="False",
                            qty_type="shares", quantity=100., max_positions=1,
                            entry_time="next_open", **fields)


def _run(missed=(), *, window=None, daily=True, core="python", through=None, **extra):
    frame, stamps = _frame()
    if through is not None:  # the run ends on this row, so the next bar is the synthetic one
        frame = frame[frame.index.get_level_values(0) <= stamps[through]]
        frame.attrs.update(timeframe="1h", bar_label="end")
    options = _hourly_options(core=core, rt_source_lifecycle=True, bar_core="off",
                              missed_entry_rows=[stamps[row] for row in missed])
    if window is not None:
        options["missed_entry_window_rows"] = window
    options.update(extra)
    strategy = _strategy(**({"decision_timeframe": "1d"} if daily else {}))
    return stamps, emit_next_bar_orders([strategy], frame, 100_000., options)


def _held(run):
    return [(row["symbol"], row["quantity"], row["entry_price"]) for row in run.positions.to_dict("records")]


# A Daily strategy reads a completed day, so the signal day's value arrives at the next day's
# FIRST hour (its decision row) and a NextOpen entry belongs to that day's SECOND hour.
ENTRY_ROW = (SIGNAL_DAY + 1) * HOURS + 1    # the entry's own open, 109.0
NEXT_HOUR = ENTRY_ROW + 1                   # the hour after it, 110.0
NEXT_DAY = (SIGNAL_DAY + 2) * HOURS         # day 3's first hour, which the entry must never reach
HOURLY_ENTRY_ROW = SIGNAL_DAY * HOURS + 1   # an hourly strategy enters on the signal day itself


def test_without_the_option_a_missed_hour_still_fills_there() -> None:
    """Today's behaviour, unchanged: the engine fills it and live's fill coverage cancels it."""
    _, run = _run(missed=(ENTRY_ROW,))
    assert _held(run) == [("AAA", 100., 100. + ENTRY_ROW)]


def test_the_entry_waits_for_the_next_hour_that_was_sent() -> None:
    _, run = _run(missed=(ENTRY_ROW,), window=1)
    assert _held(run) == [("AAA", 100., 100. + NEXT_HOUR)]


def test_the_entry_is_offered_as_an_ordinary_next_bar_order() -> None:
    """The run ends on the missed hour, which is what a live step after a missed run sees: the
    carried decision comes out as a plain market entry for the next hour, nothing held yet."""
    _, run = _run(missed=(ENTRY_ROW,), window=1, through=ENTRY_ROW)
    orders = run.orders[run.orders.action == "entry"]
    assert orders[["symbol", "order_type", "quantity"]].values.tolist() == [["AAA", "market", 100.]]
    assert _held(run) == []


def test_the_entry_is_dropped_past_the_window() -> None:
    _, run = _run(missed=(ENTRY_ROW, NEXT_HOUR), window=1)
    assert _held(run) == []


def test_a_longer_window_carries_it_further_inside_the_day() -> None:
    _, run = _run(missed=(ENTRY_ROW, NEXT_HOUR), window=2)
    assert _held(run) == [("AAA", 100., 100. + NEXT_HOUR + 1)]


def test_the_day_ends_the_carry_however_long_the_window() -> None:
    """DECISIONS 319: no next-day entry. Every later hour of the day was missed, so it dies."""
    _, run = _run(missed=tuple(range(ENTRY_ROW, NEXT_DAY)), window=10)
    assert _held(run) == []


def test_an_hourly_strategy_never_carries() -> None:
    """DECISIONS 319: the rule is for a Daily strategy inside an intraday book. An hourly
    strategy's own entry hour is named missed here, and it still fills there."""
    _, run = _run(missed=(HOURLY_ENTRY_ROW,), window=1, daily=False)
    assert [price for _, _, price in _held(run)] == [100. + HOURLY_ENTRY_ROW]


@pytest.mark.parametrize("window", [0, 1])
def test_an_unnamed_row_is_untouched_by_the_option(window) -> None:
    _, run = _run(window=window)
    assert _held(run) == [("AAA", 100., 100. + ENTRY_ROW)]


def test_the_two_latent_origins_are_refused_together() -> None:
    # a scheduled clock refuses latency even earlier, which is the same answer
    with pytest.raises(ValueError, match="latency"):
        _run(missed=(ENTRY_ROW,), window=1, fill_latency_bars=1)


def test_the_bar_core_declines_the_carry_so_the_loop_runs_it() -> None:
    """With bar_core on its default the kernel must not run the rule: it has no such slot."""
    _, run = _run(missed=(ENTRY_ROW,), window=1, bar_core="auto")
    assert _held(run) == [("AAA", 100., 100. + NEXT_HOUR)]


def test_the_rust_core_declines_the_carry_until_it_has_the_rule() -> None:
    """Two gates: the step input is not in ORDERS_STEP_INPUTS (dispatch refuses it), and the
    orders spec refuses it too in case someone ever allowlists it without the rule."""
    from photontest.engine.rust.dispatch import RustFallbackRefused
    with pytest.raises((RustFallbackRefused, ValueError), match="missed_entry"):
        _run(missed=(ENTRY_ROW,), window=1, core="rust_only")


def test_the_rust_core_still_takes_the_option_switched_off() -> None:
    """Explicit 0 is off, so it must not cost a Rust book its core."""
    from photontest.engine.rust.spec import _ALLOWED_OPTIONS
    assert _ALLOWED_OPTIONS["missed_entry_window_rows"] == {0}
