"""Target SetupScore reads the target's decision row, like the target quantity.

Two symbols both want 1 share on even rows and 0 on odd rows; ``max_per_turn=1``
admits one opening per decision, ranked by SetupScore. The score leader flips
every two rows, so the symbol opened at a fill names the score row read. The
compiler used to shift target scores one row while the driver (and live) already
read the decision row, so the score came from the row before the decision row.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest

N = 12
ROWS = np.arange(N)
TARGET = np.where(ROWS % 2 == 0, 1.0, 0.0)
SCORE_A = np.where((ROWS // 2) % 2 == 0, 2.0, 1.0)


def _matrices() -> dict[str, np.ndarray]:
    price = np.full((N, 2), 10.0)
    return {
        "O": price.copy(), "H": price.copy(), "L": price.copy(), "C": price.copy(),
        "V": np.full_like(price, 1_000_000.0),
        "is_in_universe": np.ones_like(price, dtype=np.bool_),
        "tq": np.column_stack([TARGET, TARGET]),
        "sc": np.column_stack([SCORE_A, 3.0 - SCORE_A]),
    }


@pytest.mark.parametrize(("timing", "lag"), [("next_open", 1), ("next_close", 1), ("this_close", 0)])
def test_target_setup_score_reads_the_decision_row(timing: str, lag: int) -> None:
    strategy = AdvancedStrategy(
        name="t", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="tq", qty_type="shares", setup_score="sc", max_per_turn=1,
        entry_time=timing, exit_time=timing,
    )
    options = {"use_prev_bar_for_entries": True, "liquidate_on_end": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = compile_portfolio([strategy], _matrices(), options=options, initial_capital=100_000.0)
        state = run_simulation(compiled, selector_mode="realtest", options=options)
    assert np.array_equal(compiled.strategies[0].setup_scores[:, 0], SCORE_A)
    opens = sorted(
        {(int(fill["bar_index"]), int(fill["symbol_index"]))
         for fill in state.target_state.fills
         if float(fill["signed_quantity"]) > 0 and fill.get("record_type") != "target_external_fill"}
    )
    # symbol 0 leads where SCORE_A is 2, symbol 1 elsewhere
    expected = [
        (bar, 0 if SCORE_A[bar - lag] > 1.5 else 1)
        for bar in range(lag, N)
        if TARGET[bar - lag] > 0
    ]
    assert opens == expected


RUNTIME_SCORES = ["sc + 0 * SetupSum(1)", "sc + 0 * TradeStatSum(1)"]


@pytest.mark.parametrize("score", RUNTIME_SCORES)
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_runtime_target_setup_score_ranks_like_its_static_form(timing: str, score: str) -> None:
    """A SetupScore that needs runtime evaluation used to rank on the all -inf
    compiled matrix; it is now evaluated at the decision row."""

    def opens(setup_score: str):
        strategy = AdvancedStrategy(
            name="t", position_mode="target", side="long", entry_setup="", exit_rule="",
            quantity_expr="tq", qty_type="shares", setup_score=setup_score, max_per_turn=1,
            entry_time=timing, exit_time=timing,
        )
        options = {"use_prev_bar_for_entries": True, "liquidate_on_end": False}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compiled = compile_portfolio([strategy], _matrices(), options=options, initial_capital=100_000.0)
            state = run_simulation(compiled, selector_mode="realtest", options=options)
        return compiled, sorted(
            {(int(fill["bar_index"]), int(fill["symbol_index"]))
             for fill in state.target_state.fills
             if float(fill["signed_quantity"]) > 0 and fill.get("record_type") != "target_external_fill"}
        )

    compiled, runtime = opens(score)
    assert compiled.strategies[0].setup_score_fallback_ast is not None
    _, static = opens("sc")
    assert runtime == static
    assert {symbol for _, symbol in static} == {0, 1}


def _hourly_frame() -> pd.DataFrame:
    """Two end-labelled hourly bars per day; the daily decision row is the 10:00 bar.
    Symbol A leads SetupScore on every 09:00 row, B on the 10:00 row of even days,
    where both symbols want 1 share."""
    labels = pd.DatetimeIndex(
        [f"2025-01-{day:02d} {hour}:00" for day in (6, 7, 8, 9, 10, 13) for hour in ("09", "10")]
    )
    day = np.repeat(np.arange(len(labels) // 2), 2)
    hour = np.tile([0, 1], len(labels) // 2)
    score_a = np.where((hour == 1) & (day % 2 == 0), 1.0, 5.0)
    parts = [
        pd.DataFrame(
            {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6, "sc": score,
             "tq": np.where(day % 2 == 0, 1.0, 0.0)},
            index=pd.MultiIndex.from_product([labels, [symbol]], names=["date", "symbol"]),
        )
        for symbol, score in (("A", score_a), ("B", 6.0 - score_a))
    ]
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


@pytest.mark.parametrize("score", ["sc", RUNTIME_SCORES[0]])
@pytest.mark.parametrize("timing", ["next_open", "this_close", "next_close"])
def test_scheduled_target_setup_score_reads_the_decision_row(timing: str, score: str) -> None:
    """Scheduled targets used to gather the compiled score through the source rows
    and read it through them again, so they ranked on -inf and opened A by name."""
    strategy = AdvancedStrategy(
        name="t", position_mode="target", side="long", symbols=["A", "B"], decision_timeframe="1d",
        entry_setup="", exit_rule="", quantity_expr="tq", qty_type="shares", setup_score=score,
        max_per_turn=1, entry_time=timing, exit_time=timing,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, _hourly_frame(), options={"timeframe": "1h", "liquidate_on_end": False},
                              initial_capital=100_000.0)
    fills = result["target"]["fills"]
    assert fills
    assert {fill["symbol"] for fill in fills} == {"B"}
