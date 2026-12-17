"""Wave E E2: a constant IIF StrategyScore is folded to its number, and a strategy without a candidate does not
evaluate its StrategyScore (it used to read symbol 0's missing bar on a daily clock: NaN, a strategy_score_eval
warning and score 0), on the Python loop and the Numba core."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_step_inputs import _simulate


def _frame():
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    close = 100. + np.sin(np.arange(len(index)) / 7.)
    frame = pd.DataFrame(dict(O=close, H=close + .5, L=close - .5, C=close, V=1e4), index=index)
    when, aaa = index.get_level_values("date"), index.get_level_values("symbol") == "AAA"
    frame.loc[aaa & (when >= dates[48]) & (when < dates[72]), ["O", "H", "L", "C", "V"]] = np.nan  # AAA misses a day
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _run(score, bar_core):
    strategies = [
        AdvancedStrategy(name="D", side="long", symbols=["BBB"], entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         strategy_score=score, decision_timeframe="1d", qty_type="shares", quantity=1.),
        AdvancedStrategy(name="H", side="long", symbols=["BBB"], entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         strategy_score=score, qty_type="shares", quantity=1.)]
    options = dict(timeframe="1h", bar_label="start", allocator_mode="realtest", selector_mode="realtest",
                   liquidate_on_end=True, time_index_guard="off", core="python", bar_core=bar_core)
    result, state, _ = _simulate(strategies, _frame(), options, 10_000.)
    return (result if isinstance(result, list) else [result]), state.core_path


@pytest.mark.parametrize("score", ["IIF(1 > 0, 5, 6)", "IIF(0, 0, 1000) - StratNum", "IIF(C > 0, 1000, 0) - StratNum"])
def test_strategy_score_without_candidate_or_with_constant_iif_does_not_warn(score):
    (loop, _), (core, core_path) = _run(score, "off"), _run(score, "auto")
    assert core_path == "core"
    for rows in (loop, core):
        assert [w for w in rows[0]["warning_events"] if w["handler"] == "strategy_score_eval"] == []
    assert [r["trades"] for r in core] == [r["trades"] for r in loop]
    assert [list(r["equity_curve"]) for r in core] == [list(r["equity_curve"]) for r in loop]


def test_a_constant_iif_score_is_folded_to_a_static_number():
    from photontest.engine.compiler import fold_constant_iifs
    from photontest.expr_parser import parse_expression
    assert fold_constant_iifs(parse_expression("IIF(1 > 0, 5, 6)")) == parse_expression("5")
    assert fold_constant_iifs(parse_expression("IIF(0, 0, 1000) - StratNum")) == parse_expression("1000 - StratNum")
    assert fold_constant_iifs(parse_expression("IIF(C > 0, 5, 6)")) == parse_expression("IIF(C > 0, 5, 6)")
