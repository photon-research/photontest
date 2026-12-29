from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategy_from_config,
    build_advanced_strategies_from_config,
    validate_portfolio_config,
)
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig,
    StrategyConfig,
)
from photontest.engine.run import run_backtest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.dsl_strategy_adapter import DSLStrategyAdapter
from photontest.python_strategy import PythonStrategy, PythonStrategyContractError
from photontest.rts_import import import_rts


FIXTURES = Path(__file__).parent / "fixtures" / "rts_compatibility"


def _gap_data() -> pd.DataFrame:
    raw = pd.read_csv(FIXTURES / "gap_sizing.csv")
    dates = pd.to_datetime(raw.pop("Date") + " " + raw.pop("Time"))
    symbols = raw.pop("Symbol")
    data = raw.rename(
        columns={
            "Open": "O",
            "High": "H",
            "Low": "L",
            "Close": "C",
            "Volume": "V",
        }
    )
    data.index = pd.MultiIndex.from_arrays(
        [dates, symbols], names=["date", "symbol"]
    )
    data.attrs.update(timeframe="1h", bar_label="end")
    return data


def _run_gap_strategy(*, qty_price: str | None, with_protection: bool = False) -> dict:
    strategy = AdvancedStrategy(
        name="Probe",
        side="long",
        qty_type="percent",
        quantity=0.1,
        qty_price=qty_price,
        decision_timeframe="1h",
        entry_setup="BarTime == 900 or BarTime == 1200",
        entry_limit="C + 30",
        max_positions=1,
        # native reads FillPrice as the order's price on the entry bar (kept different since 0.13.1), here written out
        exit_stop="if(BarsHeld == 0, C + 30, FillPrice) * 0.9" if with_protection else None,
        exit_rule="bars_held >= 1",
        exit_time="next_open",
        commission_fixed=0.0,
        slippage="0",
    )
    return run_backtest(
        strategy,
        _gap_data(),
        100_000.0,
        {
            "engine": "photon",
            "timeframe": "1h",
            "bar_label": "end",
            "fee_model": "commission",
            "shared_cash": True,
            "use_combined_equity": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "rt_selection_mode": "turns",
            "ambiguity_mode": "default",
            "qty_round_step": 0.0,
            "fill_price_round_step": 0.0,
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "time_index_guard": "off",
        },
    )


def test_order_price_quantity_basis_round_trips_through_strategy_config() -> None:
    config = StrategyConfig(
        name="order_price",
        entry_setup="C > 0",
        exit_rule="False",
        qty_price="order_price",
    )

    serialized = config.to_dict()
    restored = StrategyConfig.from_dict(serialized)
    strategy = build_advanced_strategy_from_config(restored)

    assert serialized["qty_price"] == "order_price"
    assert strategy.qty_price == "order_price"


def test_order_price_quantity_basis_matches_native_gap_sizing_and_fraction() -> None:
    trades = _run_gap_strategy(qty_price="order_price")["trades"]

    assert [trade["shares"] for trade in trades] == pytest.approx(
        [76.923077, 62.740385]
    )
    assert [trade["entry_price"] for trade in trades] == [120.0, 140.0]
    assert [trade["fraction"] for trade in trades] == pytest.approx([0.1, 0.1])


def test_omitted_quantity_basis_preserves_existing_python_fraction_behavior() -> None:
    trades = _run_gap_strategy(qty_price=None)["trades"]

    assert [trade["shares"] for trade in trades] == pytest.approx(
        [76.923077, 62.740385]
    )
    assert [trade["fraction"] for trade in trades] == pytest.approx(
        [0.0923076923, 0.0875]
    )


def test_order_price_entry_day_protection_matches_native_gap_behavior() -> None:
    trades = _run_gap_strategy(
        qty_price="order_price", with_protection=True
    )["trades"]

    assert [trade["shares"] for trade in trades] == pytest.approx(
        [76.923077, 62.355769]
    )
    assert [trade["exit_price"] for trade in trades] == [117.0, 140.0]
    assert [trade["exit_kind"] for trade in trades] == ["stop", "stop"]
    assert [trade["fraction"] for trade in trades] == pytest.approx([0.1, 0.1])


def test_order_price_basis_drives_runtime_exposure_while_default_stays_marked() -> None:
    def run(qty_price: str | None) -> dict:
        strategy = AdvancedStrategy(
            name="Probe",
            side="long",
            qty_type="percent",
            quantity=0.1,
            qty_price=qty_price,
            decision_timeframe="1h",
            entry_setup="BarTime == 900",
            entry_limit="C + 30",
            max_positions=1,
            exit_rule="bars_held >= 1 and NetExp > 0.097",
            exit_time="this_close",
            commission_fixed=0.0,
            slippage="0",
        )
        return run_backtest(
            strategy,
            _gap_data(),
            100_000.0,
            {
                "engine": "photon",
                "timeframe": "1h",
                "bar_label": "end",
                "shared_cash": True,
                "use_combined_equity": True,
                "working_orders_mode": "creation_time",
                "time_index_guard": "off",
            },
        )["trades"][0]

    # The limit is set from the 09:00 close, so the entry fills on the 10:00 bar (it filled the 09:00 open before
    # Wave Q4 refused that look-ahead); the order-price basis then exits one bar earlier than the marked default.
    assert run(qty_price="order_price")["exit_price"] == 125.0
    assert run(qty_price=None)["exit_price"] == 130.0


def test_imported_order_price_fixture_reaches_runtime_semantics() -> None:
    raw, notes = import_rts(FIXTURES / "gap_sizing_orderprice.rts")

    assert not [note for note in notes if note.path == "Probe.QtyPrice"]
    assert raw["strategies"][0]["qty_price"] == "order_price"

    config = PortfolioConfig.from_dict(raw)
    strategy = build_advanced_strategies_from_config(config)[0]
    result = run_backtest(
        strategy,
        _gap_data(),
        config.initial_capital,
        {
            **config.engine_options,
            "engine": "photon",
            "timeframe": "1h",
            "bar_label": "end",
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "time_index_guard": "off",
        },
    )

    assert strategy.qty_price == "order_price"
    assert [trade["shares"] for trade in result["trades"]] == pytest.approx(
        [76.923077, 62.740385]
    )
    assert [trade["fraction"] for trade in result["trades"]] == pytest.approx(
        [0.1, 0.1]
    )


def test_order_price_quantity_basis_is_rejected_by_live_safe_validation() -> None:
    config = PortfolioConfig(
        name="order_price",
        strategies=[
            StrategyConfig(
                name="order_price",
                entry_setup="C > 0",
                exit_rule="False",
                qty_price="order_price",
            )
        ]
    )

    result = validate_portfolio_config(config, live_safe=True)

    assert not result["valid"]
    assert any(
        "qty_price is Photon research/backtest only" in error
        for error in result["errors"]
    )


def _compiled_order_price_gap(
    *, setup_skip: str | None = None, with_exit: bool = False
):
    rows, columns = 4, 2
    opens = np.asarray(
        [[100.0, 50.0], [80.0, 50.0], [85.0, 50.0], [85.0, 50.0]]
    )
    entries = np.asarray(
        [[True, False], [False, False], [False, True], [False, False]]
    )
    limits = np.asarray(
        [[90.0, np.nan], [95.0, np.nan], [95.0, 55.0], [95.0, 55.0]]
    )
    matrices = {
        "O": opens,
        "H": opens + 1.0,
        "L": opens - 1.0,
        "C": opens,
        "is_in_universe": np.ones((rows, columns), dtype=np.bool_),
        "entry": entries,
        "entry_limit": limits,
    }
    if with_exit:
        matrices["exit"] = np.asarray(
            [[False, False], [False, False], [True, False], [False, False]]
        )

    class Strategy:
        name = "order_price"
        side = "long"
        max_positions = 2
        qty_type = "percent"
        quantity = 0.1
        qty_price = "order_price"
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "entry_limit"
        entry_stop = None
        exit_rule = "exit" if with_exit else "0"

    strategy = Strategy()
    strategy.setup_skip = setup_skip
    return compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )


def test_order_price_anchor_survives_default_fill_time_working_order_path() -> None:
    portfolio = _compiled_order_price_gap(with_exit=True)

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "entry_order_days": 2,
            "exit_time": "this_close",
        },
    )

    trade = state.trades[0][0]
    assert trade["entry_price"] == 80.0
    assert trade["shares"] == pytest.approx(100_000.0 * 0.1 / 90.0)
    assert trade["fraction"] == pytest.approx(0.1)


def test_position_sum_fill_fraction_uses_stored_ordered_fraction() -> None:
    portfolio = _compiled_order_price_gap(
        setup_skip="PosCount > 0 and PositionSum(FillFraction) < 0.095"
    )

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "entry_order_days": 3,
            "liquidate_on_end": False,
        },
    )

    assert bool(state.active[0, 0]) is True
    assert bool(state.active[0, 1]) is True


class _PythonGapProbe(PythonStrategy):
    name = "python_gap_probe"
    qty_type = "percent"
    quantity = 0.1
    max_positions = 1
    required_timeframes = ("1h",)

    def compile_entries(self, cache):
        hours = pd.DatetimeIndex(cache.all_dates).hour
        entries = np.zeros_like(cache.C, dtype=np.bool_)
        entries[(hours == 9) | (hours == 12)] = True
        return entries

    def compile_entry_limits(self, cache):
        return np.asarray(cache.C, dtype=float) + 30.0

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 1


class _PythonProtocolWithQtyPrice(PythonStrategy):
    name = "python_order_price"
    qty_price = "order_price"

    def compile_entries(self, cache):
        return np.zeros_like(cache.C, dtype=np.bool_)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


def test_python_strategy_sizes_at_the_order_price() -> None:
    """QtyPrice runs on the engine for Python strategies (the removed Python loop refused it)."""
    options = {
        "timeframe": "1h", "bar_label": "end", "fee_model": "commission",
        "use_prev_bar_for_entries": False, "account_model": "usd_cash_equities",
        "instrument_metadata_by_symbol": {"AAA": {"price_currency": "USD", "point_value": 1}},
        "python_worker_boundary": "diagnostic_in_process",
    }
    fractions = {}
    for qty_price in ("order_price", None):
        strategy = _PythonGapProbe()
        strategy.qty_price = qty_price
        trades = run_backtest_protocol(strategy, _gap_data(), 100_000.0, options=options)["trades"]
        fractions[qty_price] = [trade["fraction"] for trade in trades]
    assert fractions["order_price"] == pytest.approx([0.1, 0.1])
    assert fractions[None] == pytest.approx([0.0769230769, 0.08125])


def test_mixed_dsl_and_python_portfolio_is_refused() -> None:
    dsl_strategy = DSLStrategyAdapter(
        AdvancedStrategy(
            name="dsl_order_price",
            side="long",
            qty_type="shares",
            quantity=1.0,
            qty_price="order_price",
            entry_setup="False",
            exit_rule="False",
        )
    )

    with pytest.raises(PythonStrategyContractError, match="Mixed DSL and Python"):
        run_backtest_protocol([dsl_strategy, _PythonProtocolWithQtyPrice()], _gap_data())


@pytest.mark.parametrize(
    "group_kwargs",
    [
        {"groups": [{"id": "Book", "members": ["base"], "max_entries": 1}]},
        {
            "engine_options": {
                "stats_groups": {
                    "Book": {"strategies": ["base"], "max_entries": 1}
                }
            }
        },
    ],
)
def test_group_max_entries_is_rejected_by_live_safe_validation(group_kwargs) -> None:
    config = PortfolioConfig(
        name="group_max_entries",
        strategies=[
            StrategyConfig(name="base", entry_setup="C > 0", exit_rule="False")
        ],
        **group_kwargs,
    )

    result = validate_portfolio_config(config, live_safe=True)

    assert not result["valid"]
    assert any("max_entries is Photon research/backtest only" in error
               for error in result["errors"])
