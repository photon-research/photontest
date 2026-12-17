"""A selector may rank only on inputs that are complete at its freeze time."""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.selectors.contracts import normalize_selector_spec


def _frame(late_close):
    dates = pd.date_range("2024-01-02 09:35", periods=6, freq="5min")
    rows = []
    for symbol, closes in (("AAA", [100, 101, 102, 102, 102, 102]), ("BBB", [100, 100, late_close, 100, 100, 100])):
        rows += [dict(date=date, symbol=symbol, O=100., H=max(100., close), L=min(100., close), C=float(close),
                      V=1e6, is_in_universe=True) for date, close in zip(dates, closes)]
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _run(late_close, freeze, score, decision, core="python"):
    contract = normalize_selector_spec(dict(freeze_time=freeze, universe="is_in_universe", score=score, top_n=1),
                                       scope_id="strategy::probe", scope_kind="strategy", path="selector").to_dict()
    strategy = AdvancedStrategy(name="Probe", side="long", entry_setup=f"SelectedToday & BarTime = {decision}",
                                exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1, _selector_contract=contract)
    result = run_backtest(strategy, _frame(late_close), options=dict(core=core, timeframe="5m", bar_label="close",
                                                                     time_index_guard="off", liquidate_on_end=True))
    return [trade["symbol"] for trade in result["trades"]]


@pytest.mark.parametrize("core", ["python", "rust"])
def test_freeze_before_the_opening_window_finishes_is_refused(core):
    with pytest.raises(Exception, match="before the 15-minute opening window is complete"):
        _run(150, "09:35", "OpeningReturn(15)", 935, core=core)


def test_freeze_at_the_window_end_runs_and_later_prices_do_not_matter():
    assert _run(100, "09:45", "OpeningReturn(15)", 945) == ["AAA"]
    assert _run(150, "09:45", "OpeningReturn(15)", 945) == ["BBB"]  # the 09:45 close is known at a 09:45 freeze
    assert _run(100, "09:35", "OpeningReturn(5)", 935) == _run(150, "09:35", "OpeningReturn(5)", 935) == ["AAA"]
