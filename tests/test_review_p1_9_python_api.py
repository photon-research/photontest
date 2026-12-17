"""Review P1-9: the Python strategy API follows the DSL timing rules and keeps declared settings."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy


def _frame(close, *, low=None, high=None, opens=None, symbols=("AAA",)):
    idx = pd.date_range("2024-01-01", periods=len(close), freq="B")
    c = np.asarray(close, dtype=float)
    o = c if opens is None else np.asarray(opens, dtype=float)
    h = c + 0.5 if high is None else np.asarray(high, dtype=float)
    lo = c - 0.5 if low is None else np.asarray(low, dtype=float)
    parts = [
        pd.DataFrame({"date": idx, "symbol": s, "O": o, "H": h, "L": lo, "C": c, "V": 1e6})
        for s in symbols
    ]
    df = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    df.attrs.update(
        account_model="usd_cash_equities",
        python_worker_boundary="diagnostic_in_process",
        instrument_metadata_by_symbol={
            s: {"price_currency": "USD", "point_value": 1} for s in symbols
        },
    )
    return df


class _EnterFirstBar(PythonStrategy):
    name = "enter_first"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache):
        e = np.zeros_like(cache.C, dtype=bool)
        e[0] = True
        return e

    def evaluate_exit(self, *args):
        return False


class _Trail(_EnterFirstBar):
    name = "trail"

    def evaluate_exit_stop(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return float(arrays["C"][bar] - 3.0)


def test_trailing_stop_trails():
    close = np.r_[np.linspace(100, 130, 20), [115.0, 114.0, 113.0]]
    r = run_backtest_protocol(_Trail(), _frame(close), 100_000.0)
    trade = r["trades"][0]
    # The stop set at bar 19's close (130 - 3) is hit by bar 20, which opens through it at 115:
    # it fills at that open (the removed Python loop filled at 127, a price the bar never traded).
    assert trade["exit_date"] == 20
    assert trade["exit_price"] == pytest.approx(115.0)


class _MovingTarget(_EnterFirstBar):
    name = "moving_target"

    def evaluate_exit_limit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return float(arrays["C"][bar] + 5.0)


def test_exit_limit_is_re_evaluated_every_bar():
    close = [100.0, 100.0, 101.0, 102.0, 102.0]
    high = [100.5, 100.5, 101.5, 102.5, 107.5]
    r = run_backtest_protocol(_MovingTarget(), _frame(close, high=high), 100_000.0)
    # A frozen first target (100 + 5) would fill at 105; the bar-3 target is 107.
    assert r["trades"][0]["exit_date"] == 4
    assert r["trades"][0]["exit_price"] == pytest.approx(107.0)


class _LimitAtOwnLow(PythonStrategy):
    name = "own_low"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache):
        e = np.zeros_like(cache.C, dtype=bool)
        e[1] = True
        return e

    def compile_entry_limits(self, cache):
        return cache.L.copy()

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 2


def test_entry_limit_uses_previous_bar_price():
    close = [100.0, 100.0, 101.0, 101.0]
    low = [99.5, 99.0, 100.0, 100.0]
    r = run_backtest_protocol(_LimitAtOwnLow(), _frame(close, low=low), 100_000.0)
    # The bar-1 limit (99) is only known after bar 1; bar 2 never trades down to it.
    assert r["trades"] == []


def test_entry_limit_fills_on_the_next_bar():
    close = [100.0, 100.0, 99.0, 99.0]
    low = [99.5, 99.0, 98.5, 98.5]
    opens = [100.0, 100.0, 99.5, 99.0]
    r = run_backtest_protocol(
        _LimitAtOwnLow(), _frame(close, low=low, opens=opens), 100_000.0,
        options={"liquidate_on_end": True},
    )
    assert r["trades"][0]["entry_date"] == 2
    assert r["trades"][0]["entry_price"] == pytest.approx(99.0)


def test_multi_strategy_entry_limit_fills_on_the_next_bar():
    close = [100.0, 100.0, 101.0, 101.0]
    low = [99.5, 99.0, 100.0, 100.0]
    a, b = _LimitAtOwnLow(), _LimitAtOwnLow()
    a.name, b.name = "a", "b"
    out = run_backtest_protocol([a, b], _frame(close, low=low, symbols=("AAA", "BBB")), 200_000.0)
    assert all(row["trades"] == [] for row in out)


class _HundredSharesLimit(PythonStrategy):
    name = "hundred"
    max_positions = 1
    qty_type = "shares"
    quantity = 100

    def compile_entries(self, cache):
        e = np.zeros_like(cache.C, dtype=bool)
        e[0] = True
        return e

    def compile_entry_limits(self, cache):
        return cache.C * 0.95

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 2


def test_limit_order_100_shares_buys_100():
    close = [100.0, 96.0, 96.0, 96.0]
    low = [99.5, 94.0, 95.5, 95.5]
    r = run_backtest_protocol(_HundredSharesLimit(), _frame(close, low=low), 100_000.0)
    assert r["trades"][0]["shares"] == pytest.approx(100.0)


def test_fixed_count_stop_order_buys_the_count():
    class _FixedStop(_HundredSharesLimit):
        qty_type = "shares"
        quantity = 3

        def compile_entry_limits(self, cache):
            return None

        def compile_entry_stops(self, cache):
            return cache.C * 1.02

    close = [100.0, 103.0, 103.0, 103.0]
    high = [100.5, 103.5, 103.5, 103.5]
    r = run_backtest_protocol(_FixedStop(), _frame(close, high=high), 100_000.0,
                              options={"liquidate_on_end": True})
    assert r["trades"][0]["shares"] == pytest.approx(3.0)


def _target(name, weight):
    class _T(PythonStrategy):
        position_mode = "target"
        qty_type = "weight"
        quantity = 1.0

        def compile_targets(self, ctx):
            return {s: weight for s in ctx.managed_symbols}

    t = _T()
    t.name = name
    return t


def test_multi_strategy_target_has_portfolio_row():
    from photontest.result_helpers import _portfolio_result

    rng = np.random.default_rng(1)
    close = 100 + rng.standard_normal(40).cumsum()
    out = run_backtest_protocol(
        [_target("t1", 0.2), _target("t2", 0.3)],
        _frame(close, symbols=("AAA", "BBB")),
        100_000.0,
    )
    names = [row.get("strategy_name") for row in out]
    assert names == ["t1", "t2", "PORTFOLIO"]
    assert _portfolio_result(out)["strategy_name"] == "PORTFOLIO"


def test_portfolio_result_refuses_a_list_without_portfolio_row():
    from photontest.result_helpers import _portfolio_result

    with pytest.raises(ValueError, match="PORTFOLIO"):
        _portfolio_result([{"strategy_name": "a"}, {"strategy_name": "b"}])
    assert _portfolio_result([{"strategy_name": "solo"}])["strategy_name"] == "solo"


def test_class_declared_short_survives_portfolio_json():
    from photontest import register_python_strategy
    from photontest.app_services.adapters.photontest_adapter import build_protocol_strategy_from_config
    from photontest.app_services.domain.portfolio_config import StrategyConfig
    from photontest.python_strategy_registry import python_strategy_registry

    class ShortOne(PythonStrategy):
        strategy_id = "tests.review_p1_9.short_one"
        side = "short"
        max_positions = 1
        qty_type = "money"
        quantity = 5_000.0

        def compile_entries(self, cache):
            return np.zeros_like(cache.C, dtype=bool)

        def evaluate_exit(self, *args):
            return False

    if ShortOne.strategy_id not in python_strategy_registry.ids():
        register_python_strategy(ShortOne)
    s = build_protocol_strategy_from_config(
        StrategyConfig(name="my_short", strategy_type="python", python_strategy_id=ShortOne.strategy_id)
    )
    assert (s.name, s.side, s.max_positions, s.qty_type, s.quantity) == (
        "my_short", "short", 1, "money", 5_000.0,
    )
    s2 = build_protocol_strategy_from_config(
        StrategyConfig(
            name="my_short", strategy_type="python", python_strategy_id=ShortOne.strategy_id,
            max_positions=3, quantity=7_000.0,
        )
    )
    assert (s2.side, s2.max_positions, s2.quantity) == ("short", 3, 7_000.0)


_DSL = {"name": "s", "entry_setup": "C > 1", "exit_rule": "C < 1"}


@pytest.mark.parametrize(
    "patch, field",
    [
        ({"initial_capital": -5}, "initial_capital"),
        ({"initial_capital": 0}, "initial_capital"),
        ({"strategies": [{**_DSL, "max_positions": 2.7}]}, "s.max_positions"),
    ],
)
def test_invalid_portfolio_numbers_rejected(patch, field):
    from photontest.config_schema import validate_portfolio_dict

    raw = {"name": "p", "strategies": [_DSL], **patch}
    _, notes = validate_portfolio_dict(raw)
    errors = [n for n in notes if n.level == "error"]
    assert [n.path for n in errors] == [field], notes


def test_leveraged_percent_quantity_stays_valid():
    # RealTest imports "Quantity: 150" Percent as 1.5; margin books use it.
    from photontest.config_schema import validate_portfolio_dict

    raw = {"name": "p", "strategies": [{**_DSL, "qty_type": "percent", "quantity": 1.5}]}
    _, notes = validate_portfolio_dict(raw)
    assert [n for n in notes if n.level == "error"] == []


def test_nan_in_trades_saved_as_null():
    from photontest.app_services.adapters.photontest_adapter import convert_to_result_model
    from photontest.app_services.domain.models import RunSpec

    results = {
        "final_equity": 110000,
        "equity_curve": [100000.0, float("nan"), 110000.0],
        "trades": [{"symbol": "SPY", "pnl": float("nan"), "entry_price": 100, "exit_price": 105}],
        "gross_exposure_frac": [0.0, float("inf"), 0.5],
    }
    spec = RunSpec("Test", "dummy", "2024-01-01", "2024-03-01")
    model = convert_to_result_model("r1", spec, results, {"CAGR": 0.1}, lambda e: None)
    payload = json.loads(model.to_json())
    assert payload["trades"][0]["pnl"] is None
    assert payload["equity_curves"]["Combined"][1] is None
    assert payload["exposure"]["Combined"][1] is None


def test_builtin_moving_average_warmup_follows_lookback():
    from photontest import create_python_strategy

    s = create_python_strategy("photontest.example.moving_average", {"lookback": 50})
    close = np.linspace(100, 160, 80)
    r = run_backtest_protocol(s, _frame(close), 100_000.0, options={"liquidate_on_end": True})
    assert r["python_execution_contracts"][0]["warmup_bars"] == 50
    assert r["trades"][0]["entry_date"] >= 50


def test_missing_project_root_is_one_load_error(tmp_path):
    from photontest.python_strategy_registry import PythonStrategyRegistry, discover_python_strategies

    result = discover_python_strategies(
        registry=PythonStrategyRegistry(),
        entry_points=[],
        project_modules=[],
        allowed_project_roots=[tmp_path / "missing"],
    )
    assert [(e["source"], e["error_type"]) for e in result["load_errors"]] == [
        ("project_root", "FileNotFoundError")
    ]


def test_contract_load_error_keeps_its_message():
    from photontest.python_strategy_registry import PythonStrategyRegistry, discover_python_strategies

    result = discover_python_strategies(
        registry=PythonStrategyRegistry(),
        entry_points=[],
        project_modules=["tests.test_review_p1_9_python_api"],
        allowed_project_roots=[],
    )
    assert result["load_errors"][0]["message"] == "trusted project roots are required"
