"""An order filled at today's open may not read another symbol's unfinished bar through Extern."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _daily_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=8)
    rows = [{"date": date, "symbol": symbol, "O": 100., "H": 100., "L": 100., "C": 100., "V": 1e6,
             "is_in_universe": True, "tradable": symbol == "AAA"}
            for date in dates for symbol in ("AAA", "SPY", "V")]
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.loc[(dates[4], "SPY"), ["H", "C"]] = 200.
    return frame


def _hourly_frame() -> pd.DataFrame:
    stamps = [day + pd.Timedelta(hours=14 + hour) for day in pd.bdate_range("2026-01-05", periods=4)
              for hour in range(7)]
    rows = [{"date": stamp, "symbol": "AAA", "O": 100., "H": 100., "L": 100., "C": 100., "V": 1e6,
             "is_in_universe": True, "tradable": True} for stamp in stamps]
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _run(frame, field, expression, *, options=None, **strategy_fields):
    fields = {"entry_setup": "tradable", field: expression} if field != "entry_setup" else {
        "entry_setup": f"tradable and {expression}"}
    strategy = AdvancedStrategy(name="Probe", side="long", exit_rule="False", max_positions=1,
                                qty_type="shares", quantity=1, **fields, **strategy_fields)
    return run_backtest([strategy], frame, 100_000., {
        "use_prev_bar_for_entries": False, "liquidate_on_end": True, "core": "python", **(options or {})})


@pytest.mark.parametrize("field", ["entry_setup", "setup_score", "setup_skip", "entry_skip", "quantity_expr",
                                   "qty_final", "strategy_score", "entry_score", "category"])
@pytest.mark.parametrize("read", ["C", "H", "L", "V"])
def test_same_bar_foreign_read_is_refused_with_strategy_field_and_fix(field, read):
    with pytest.raises(ValueError) as refused:
        _run(_daily_frame(), field, f"Extern(SPY, {read}) > 0")
    message = str(refused.value)
    assert "'Probe'" in message and field in message and "entry_time" in message and "[1]" in message


@pytest.mark.parametrize("options", [{"library": {"Spy": "Extern(SPY, C)"}},
                                     {"data_definitions": {"spy_close": {"expression": "Extern(SPY, C)", "bar_size": "1d"}}}])
def test_same_bar_foreign_read_through_library_or_data_is_refused(options):
    name = next(iter(next(iter(options.values()))))
    with pytest.raises(ValueError, match="look-ahead"):
        _run(_daily_frame(), "setup_skip", f"{name} < 150", options=options)


@pytest.mark.parametrize("expression", ["Extern(SPY, ATR(3)) > 0", "Extern(SPY, Highest(3)) > 0",
                                        "Extern(SPY, Avg(C, 3)) > 0"])
def test_hidden_or_unfinished_indicator_inputs_are_refused(expression):
    with pytest.raises(ValueError, match="look-ahead"):
        _run(_daily_frame(), "entry_setup", expression)


@pytest.mark.parametrize("expression", [
    "Correl(C[1], Extern(SPY, C[1]), 3) > -2",
    "Beta(C[1], Extern(SPY, C[1]), 3) > -99",
    "Spearman(O, Extern(SPY, O), 3) > -2",
    "PercentRank(C[1], 3) >= 0",
    "Correl(C, Extern(SPY, C), 3)[1] > -2",
])
def test_lagged_rolling_pairs_run(expression):
    _run(_daily_frame(), "entry_setup", expression)


@pytest.mark.parametrize("expression", [
    "Correl(C, Extern(SPY, C), 3) > -2",
    "Correl(C[1], Extern(SPY, C), 3) > -2",
    "Correl(C, Extern(SPY, C[1]), 3) > -2",
    "Beta(C[1], Extern(SPY, H), 3) > -99",
    "PercentRank(5) > 0",
])
def test_rolling_pair_with_an_unfinished_side_is_refused(expression):
    with pytest.raises(ValueError, match="look-ahead"):
        _run(_daily_frame(), "entry_setup", expression)


def test_unlagged_coarse_close_fills_only_after_the_coarse_bar_ends():
    # Row 13 is the last hourly bar of a day and carries that day's close; its first use is the next bar's open.
    frame = _hourly_frame()
    frame.loc[(frame.index.get_level_values("date")[13], "AAA"), ["H", "C"]] = 200.
    results = _run(frame, "entry_setup", "Extern(~Daily, C) > 150", options={"timeframe": "1h"})
    assert results["trades"][0]["entry_date"] == 14


@pytest.mark.parametrize("expression", [
    "Extern(SPY, O) > 0",
    "Extern(SPY, C[1]) > 0",
    "Extern(SPY, C[2]) > 0",
    "Extern(SPY, C)[1] > 0",
    "Extern(V, O) > 0",
    "Extern(SPY, Avg(O, 3)) > 0",
    "Extern(SPY, Avg(C[1], 3)) > 0",
    "Extern(SPY, Highest(H[1], 3)) > 0",
])
def test_known_at_the_open_reads_still_run(expression):
    results = _run(_daily_frame(), "entry_setup", expression)
    assert results["trades"]


@pytest.mark.parametrize("expression", ["Extern(~Daily, C[1]) > 0", "Extern(~Daily, C)[1] > 0"])
def test_completed_coarse_read_still_runs(expression):
    results = _run(_hourly_frame(), "entry_setup", expression, options={"timeframe": "1h"})
    assert results["trades"]


@pytest.mark.parametrize("entry_time", ["this_close", "next_open", "next_close"])
def test_explicit_entry_time_still_runs(entry_time):
    results = _run(_daily_frame(), "entry_setup", "Extern(SPY, C) > 150", entry_time=entry_time)
    assert results["trades"]
