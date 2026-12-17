"""The library must bound loaded history, not rely on PeriodSelected metadata."""
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from examples.strategy_library.research_presets import RESEARCH_PRESETS


def test_analysis_end_marks_period_selected_but_does_not_truncate_evaluation():
    dates = pd.bdate_range("2026-01-05", periods=6)
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    data = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.}, index=index)
    strategy = AdvancedStrategy(name="Always", side="long", entry_setup="C > 0",
        exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1, max_positions=1)
    result = run_backtest(strategy, data, initial_capital=1000.,
        options={"bar_core": "off", "analysis_start": "2026-01-05", "analysis_end": "2026-01-06"})
    row = result[0] if isinstance(result, list) else result
    assert pd.Timestamp(row["bar_dates"][-1]) == dates[-1]
    assert len(row["equity_curve"]) == len(dates)
    assert any(trade["entry_date"] > 1 for trade in row["trades"])


def test_research_presets_bound_data_loading_at_their_intended_analysis_end():
    for name, preset in RESEARCH_PRESETS.items():
        assert preset["end_date"] == preset["engine_options"]["analysis_end"], name
