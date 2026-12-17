"""Python execution fixes with hand-worked fill quantities and outcomes."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame(opens, highs, lows, closes):
    dates = pd.bdate_range("2024-01-02", periods=len(opens))
    index = pd.MultiIndex.from_product([dates, ["X"]], names=["date", "symbol"])
    return pd.DataFrame(dict(O=opens, H=highs, L=lows, C=closes, V=1000.0), index=index)


def _run(strategies, frame, bar_core, **options):
    return run_backtest(strategies, frame, 1_000_000.0, {
        "core": "python", "bar_core": bar_core, "timeframe": "1d", "liquidate_on_end": True,
        "fee_bps": 0.0, "slippage_bps": 0.0, **options,
    })


def _strategy(**kwargs):
    spec = dict(name="S", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 1",
                qty_type="shares", quantity=500, entry_time="next_open", max_positions=1)
    return AdvancedStrategy(**{**spec, **kwargs})


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_cancelled_spill_does_not_age_the_replacement_order(bar_core):
    close = [10.0, 10.2, 10.1, 10.2, 10.19, 10.15, 10.1, 10.1, 10.1, 10.1]
    open_ = [10.0, 10.0, 10.1, 10.15, 10.25, 10.19, 10.15, 10.1, 10.1, 10.1]
    high, low = np.maximum(open_, close) + 0.01, np.minimum(open_, close) - 0.005
    low[5] = 10.1
    strategy = _strategy(entry_setup="C > C[1]", exit_rule="BarsHeld >= 2", quantity=100,
                         entry_limit="C*0.998", entry_time="intraday")
    result = _run(strategy, _frame(open_, high, low, close), bar_core, allocator_mode="realtest",
                  selector_mode="realtest", entry_order_days=2, max_volume_participation=0.01,
                  volume_overflow="spill")
    trades = result["trades"]
    assert [(t["entry_date"], t["exit_date"], t["shares"]) for t in trades] == [(2, 4, 20), (5, 7, 20)]
    assert trades[1]["entry_price"] == pytest.approx(10.1648, abs=0.0001)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("model, coefficient, fill", [
    ("impact_model", 0.1, 100.1),
    ("slippage_model", 0.1, 101.0),
])
def test_impact_prices_the_quantity_that_fills(bar_core, model, coefficient, fill):
    result = _run(_strategy(), _frame(*([[100.0] * 6] * 4)), bar_core, max_volume_participation=0.01,
                  **{model: "linear" if model == "impact_model" else "sqrt_impact", f"{model}_coef": coefficient})
    assert len(result["trades"]) == 1
    assert result["trades"][0]["shares"] == pytest.approx(10.0)
    assert result["trades"][0]["entry_price"] == pytest.approx(fill, abs=0.0001)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_impact_that_prices_a_short_entry_below_zero_leaves_no_position(bar_core):
    result = _run(_strategy(side="short"), _frame(*([[100.0] * 6] * 4)), bar_core,
                  slippage_model="sqrt_impact", slippage_model_coef=2.0)
    assert result["trades"] == []
    assert any(warning["handler"] == "nonpositive_fill_price" for warning in result["engine_warning_details"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_library_extern_reads_the_strategy_at_runtime(bar_core):
    frame = _frame(*([[100.0] * 6] * 4))
    book = [_strategy(name="Signal", entry_setup="0"),
            _strategy(quantity_expr="Size")]
    result = _run(book, frame, bar_core, allocator_mode="realtest", selector_mode="realtest",
                  library={"Ref": "Extern(@Signal, C)", "Size": "If(Ref > 0, 15, 0)"})
    owner = next(row for row in result if row["name"] == "S")
    assert len(owner["trades"]) == 1
    assert owner["trades"][0]["shares"] == pytest.approx(15.0)


def test_priced_out_target_does_not_create_an_external_fill():
    strategy = _strategy(position_mode="target", entry_setup="", exit_rule="", quantity_expr="-500")
    result = _run(strategy, _frame(*([[100.0] * 6] * 4)), "off",
                  slippage_model="sqrt_impact", slippage_model_coef=2.0)
    assert result["trades"] == []
    assert any(warning["handler"] == "nonpositive_fill_price" for warning in result["engine_warning_details"])
