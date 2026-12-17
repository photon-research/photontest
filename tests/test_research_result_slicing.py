from __future__ import annotations

import pytest

from photontest.metrics.calculator import MetricsCalculator
from photontest.research.optimizer import _curve_to_returns
from photontest.research.result_slicing import slice_economic_result


def _trade(entry, exit_, pnl):
    return {
        "entry_date": entry,
        "exit_date": exit_,
        "entry_price": 100.0,
        "shares": 1,
        "pnl": pnl,
        "bars_held": exit_ - entry,
    }


def test_slice_uses_exit_attribution_and_rebases_all_economic_evidence():
    result = {
        "equity_curve": [100.0, 99.0, 99.0, 104.0, 111.0],
        "equity_curve_alloc": [100.0, 99.0, 99.0, 104.0, 111.0],
        "portfolio_equity_curve": [100.0, 99.0, 99.0, 104.0, 111.0],
        "position_history": [1, 1, 1, 1, 0],
        "gross_exposure_frac": [1.0, 1.0, 1.0, 0.5, 0.0],
        "net_exposure_frac": [1.0, 1.0, 1.0, 0.5, 0.0],
        "bar_dates": ["d0", "d1", "d2", "d3", "d4"],
        "trades": [
            _trade(0, 1, -1.0),       # warm-up only: excluded
            _trade(1, 3, 5.0),        # spans boundary: realized OOS, included
            _trade(3, 4, 7.0),        # OOS only: included
        ],
        "order_history": [
            {"bar": 1, "kind": "warmup"},
            {"bar": 3, "kind": "oos"},
        ],
        "initial_capital": 100.0,
        "final_equity": 111.0,
        "account_summary": {"final_equity": 111.0},
    }

    sliced = slice_economic_result(result, start=3, stop=5)

    assert sliced["equity_curve"] == [104.0, 111.0]
    assert sliced["bar_dates"] == ["d3", "d4"]
    assert sliced["position_history"] == [1, 0]
    assert sliced["gross_exposure_frac"] == [0.5, 0.0]
    assert [trade["pnl"] for trade in sliced["trades"]] == [5.0, 7.0]
    assert [(trade["entry_date"], trade["exit_date"]) for trade in sliced["trades"]] == [
        (-2, 0),
        (0, 1),
    ]
    assert sliced["order_history"] == [{"bar": 0, "kind": "oos"}]
    assert sliced["initial_capital"] == 99.0
    assert sliced["final_equity"] == 111.0
    assert sliced["sample_trade_attribution"] == "exit_in_window"
    assert "account_summary" not in sliced

    calculator = MetricsCalculator(sliced)
    metrics = calculator.calculate_all()
    assert metrics["Exits"] == 2
    assert metrics["NetProfit"] == 12.0
    assert calculator.returns.tolist() == pytest.approx([104.0 / 99.0 - 1.0, 111.0 / 104.0 - 1.0])
    assert calculator.exposure.tolist() == [0.5, 0.0]


def test_slice_carries_preceding_mark_into_two_point_and_one_bar_sample_returns():
    result = {
        "equity_curve": [100.0, 110.0, 121.0],
        "bar_dates": ["d0", "d1", "d2"],
        "initial_capital": 95.0,
        "final_equity": 121.0,
        "trades": [],
    }

    two_point = slice_economic_result(result, start=1, stop=3)
    assert two_point["equity_curve"] == [110.0, 121.0]
    assert two_point["bar_dates"] == ["d1", "d2"]
    assert two_point["initial_capital"] == 100.0
    assert MetricsCalculator(two_point).calculate_all()["NetProfit"] == 21.0
    assert MetricsCalculator(two_point).returns.tolist() == pytest.approx([0.10, 0.10])

    one_bar = slice_economic_result(result, start=1, stop=2)
    calculator = MetricsCalculator(one_bar)
    assert one_bar["bar_dates"] == ["d1"]
    assert calculator.returns.tolist() == pytest.approx([0.10])
    assert calculator.calculate_all()["NetProfit"] == 10.0


def test_slice_at_zero_uses_declared_opening_capital_without_inventing_a_date():
    result = {
        "equity_curve": [110.0],
        "bar_dates": ["d0"],
        "initial_capital": 100.0,
        "final_equity": 110.0,
        "trades": [],
    }

    sliced = slice_economic_result(result, start=0, stop=1)
    calculator = MetricsCalculator(sliced)
    assert sliced["bar_dates"] == ["d0"]
    assert sliced["equity_curve"] == [110.0]
    assert sliced["initial_capital"] == 100.0
    assert calculator.returns.tolist() == pytest.approx([0.10])


def test_sample_return_helper_preserves_existing_invalid_base_convention():
    assert _curve_to_returns([110.0], initial_capital=0.0) == []
    assert _curve_to_returns([110.0], initial_capital=-100.0) == pytest.approx([-2.1])

    zero_opening = slice_economic_result(
        {
            "equity_curve": [110.0],
            "initial_capital": 0.0,
            "final_equity": 110.0,
            "trades": [],
        },
        start=0,
        stop=1,
    )
    assert MetricsCalculator(zero_opening).returns.tolist() == []


def test_full_engine_metrics_and_return_helper_keep_their_existing_timing():
    full_result = {
        "equity_curve": [100.0, 110.0, 121.0],
        "initial_capital": 95.0,
        "final_equity": 121.0,
        "trades": [],
    }

    calculator = MetricsCalculator(full_result)
    assert calculator.returns.tolist() == pytest.approx([0.10, 0.10])
    assert _curve_to_returns(full_result["equity_curve"]) == pytest.approx([0.10, 0.10])


def test_slice_rejects_trade_without_integer_realization_index():
    result = {
        "equity_curve": [100.0, 101.0],
        "trades": [{"entry_date": 0, "exit_date": "2026-01-02", "pnl": 1.0}],
    }

    try:
        slice_economic_result(result, start=1, stop=2)
    except ValueError as exc:
        assert "integer bar index" in str(exc)
    else:
        raise AssertionError("ambiguous trade date must fail closed")


def test_slice_at_zero_rejects_missing_declared_opening_capital():
    with pytest.raises(ValueError, match="declared initial_capital"):
        slice_economic_result(
            {"equity_curve": [110.0], "bar_dates": ["d0"], "trades": []},
            start=0,
            stop=1,
        )
