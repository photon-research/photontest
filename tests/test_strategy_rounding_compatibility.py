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
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.rts_import import import_rts


FIXTURES = Path(__file__).parent / "fixtures" / "rts_compatibility"


def _base_matrices(rows: int = 2, columns: int = 2) -> dict[str, np.ndarray]:
    return {
        "O": np.full((rows, columns), 10.0),
        "H": np.full((rows, columns), 11.0),
        "L": np.full((rows, columns), 9.0),
        "C": np.full((rows, columns), 10.0),
        "V": np.full((rows, columns), 1_000.0),
    }


def _shares_strategy(
    name: str,
    *,
    symbols: list[str] | None = None,
    qty_round: str | float | None = None,
    price_round: str | float | None = None,
    vars: dict[str, str] | None = None,
) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        symbols=symbols,
        entry_setup="O > 0",
        exit_rule="False",
        qty_type="shares",
        quantity=12.99,
        qty_round=qty_round,
        price_round=price_round,
        vars=vars,
        max_positions=1,
    )


def test_round_fields_round_trip_and_compile_scalar_fast_path() -> None:
    config = StrategyConfig(
        name="rounding",
        entry_setup="O > 0",
        exit_rule="False",
        qty_round=0,
        price_round="price_step",
        vars={"price_step": "0.1"},
    )

    restored = StrategyConfig.from_dict(config.to_dict())
    strategy = build_advanced_strategy_from_config(restored)
    portfolio = compile_portfolio(
        [strategy],
        _base_matrices(columns=1),
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    compiled = portfolio.strategies[0]

    assert restored.qty_round == 0
    assert restored.price_round == "price_step"
    assert compiled.qty_round == 0.0
    assert compiled.qty_round_matrix is None
    assert compiled.price_round == pytest.approx(0.1)
    assert compiled.price_round_matrix is None


def test_imported_data_expression_reaches_per_strategy_qty_round_runtime() -> None:
    raw, notes = import_rts(FIXTURES / "dvf_shared_fill.rts")
    assert not [note for note in notes if note.level == "error"]
    assert raw["strategies"][0]["qty_round"] == "Step"

    config = PortfolioConfig.from_dict(raw)
    strategy = build_advanced_strategies_from_config(config)[0]
    data = pd.read_csv(FIXTURES / "daily_with_step.csv")
    dates = pd.to_datetime(data.pop("Date"))
    symbols = data.pop("Symbol")
    data = data.rename(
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

    result = run_backtest(
        strategy,
        data,
        config.initial_capital,
        {
            **config.engine_options,
            "engine": "photon",
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "time_index_guard": "off",
        },
    )

    assert [trade["shares"] for trade in result["trades"]] == pytest.approx(
        [0.9, 0.9, 0.9]
    )


def test_imported_uniform_price_round_reaches_limit_trigger_runtime(
    tmp_path: Path,
) -> None:
    script = tmp_path / "uniform_price_round.rts"
    script.write_text(
        "\n".join(
            [
                "Strategy: Probe",
                "    Side: Long",
                "    EntrySetup: True",
                "    EntryLimit: 10.06",
                "    ExitRule: False",
                "    MaxPositions: 1",
                "    QtyType: Shares",
                "    Quantity: 1",
                "    QtyRound: 0",
                "    PriceRound: 0.1",
            ]
        ),
        encoding="utf-8",
    )
    raw, notes = import_rts(script)
    assert not [note for note in notes if note.level == "error"]
    assert raw["strategies"][0]["price_round"] == pytest.approx(0.1)

    config = PortfolioConfig.from_dict(raw)
    strategy = build_advanced_strategies_from_config(config)[0]
    dates = pd.date_range("2025-01-01", periods=2, freq="D")
    data = pd.DataFrame(
        {
            "O": [10.2, 10.2],
            "H": [10.2, 10.2],
            "L": [10.08, 10.08],
            "C": [10.15, 10.15],
            "V": [1_000.0, 1_000.0],
        },
        index=pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["date", "symbol"]
        ),
    )
    result = run_backtest(
        strategy,
        data,
        config.initial_capital,
        {
            **config.engine_options,
            "engine": "photon",
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "time_index_guard": "off",
        },
    )

    assert result["trades"][0]["entry_price"] == pytest.approx(10.1)


def test_parameter_expression_reaches_scalar_round_fast_path() -> None:
    dates = pd.date_range("2025-01-01", periods=2, freq="D")
    frame = pd.DataFrame(
        {"O": 10.0, "H": 11.0, "L": 9.0, "C": 10.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [dates, ["AAA"]], names=["date", "symbol"]
        ),
    )
    strategy = _shares_strategy("parameter", qty_round="RoundStep")

    result = run_backtest(
        strategy,
        frame,
        1_000.0,
        {
            "engine": "photon",
            "parameters": {"RoundStep": 10.0},
            "use_prev_bar_for_entries": False,
            "liquidate_on_end": True,
        },
    )

    assert result["trades"][0]["shares"] == 10.0


@pytest.mark.parametrize(
    "selector_mode", ["sequential", "realtest"],
)
def test_dynamic_qty_round_is_isolated_by_strategy_and_symbol(
    selector_mode
) -> None:
    matrices = _base_matrices()
    matrices["Step"] = np.asarray([[1.0, 10.0], [1.0, 10.0]])
    strategies = [
        _shares_strategy("one", symbols=["AAA"], qty_round="Step"),
        _shares_strategy("ten", symbols=["BBB"], qty_round="Step"),
    ]
    portfolio = compile_portfolio(
        strategies,
        matrices,
        symbols=["AAA", "BBB"],
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )

    options = {
        "use_prev_bar_for_entries": False,
        "liquidate_on_end": False,
        "qty_round_step": 0.0,
    }
    if selector_mode == "realtest":
        options["allocator_mode"] = "realtest"
    state = run_simulation(
        portfolio,
        selector_mode=selector_mode,
        options=options,
    )

    assert state.shares[0, 0] == 12.0
    assert state.shares[1, 1] == 10.0


def test_identical_round_formulas_share_readonly_compiled_values() -> None:
    matrices = _base_matrices()
    matrices["Step"] = np.asarray([[0.1, 0.2], [0.3, 0.4]])
    strategies = [
        _shares_strategy("first", price_round="Step * scale", vars={"scale": "1"}),
        _shares_strategy("second", price_round="Step * scale", vars={"scale": "1"}),
        _shares_strategy("different", price_round="Step * scale", vars={"scale": "2"}),
    ]
    portfolio = compile_portfolio(
        strategies, matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    first, second, different = [s.price_round_matrix for s in portfolio.strategies]
    assert first is second
    assert first is not different
    assert first is not None and different is not None
    assert not first.flags.writeable
    np.testing.assert_array_equal(first, matrices["Step"])
    np.testing.assert_array_equal(different, 2 * matrices["Step"])
    assert matrices["Step"].flags.writeable


def test_dynamic_qty_round_freezes_at_order_creation() -> None:
    matrices = {
        "O": np.asarray([[10.0], [8.0], [8.0]]),
        "H": np.asarray([[10.0], [9.0], [9.0]]),
        "L": np.asarray([[9.5], [7.0], [7.0]]),
        "C": np.asarray([[10.0], [8.0], [8.0]]),
        "V": np.full((3, 1), 1_000.0),
        "entry": np.asarray([[True], [False], [False]]),
        "limit": np.full((3, 1), 9.0),
        "Step": np.asarray([[3.0], [5.0], [5.0]]),
    }

    class Strategy:
        name = "staged"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 20.0
        qty_round = "Step"
        price_round = 0.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "limit"
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )

    def run():
        return run_simulation(
            portfolio,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "working_orders_mode": "creation_time",
                "entry_order_days": 3,
                "liquidate_on_end": False,
            },
        )

    assert run().shares[0, 0] == 18.0


def test_dynamic_qty_round_next_open_uses_setup_row_step() -> None:
    matrices = {
        "O": np.asarray([[9.0], [10.0], [10.0]]),
        "H": np.asarray([[9.0], [10.0], [10.0]]),
        "L": np.asarray([[9.0], [10.0], [10.0]]),
        "C": np.asarray([[9.0], [10.0], [10.0]]),
        "V": np.full((3, 1), 1_000.0),
        "entry": np.asarray([[True], [False], [False]]),
        "Step": np.asarray([[3.0], [5.0], [5.0]]),
    }
    strategy = AdvancedStrategy(
        name="next_open_round",
        side="long",
        max_positions=1,
        qty_type="shares",
        quantity=20.0,
        qty_round="Step",
        entry_setup="entry",
        entry_time="next_open",
        exit_rule="False",
    )
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": True},
        initial_capital=1_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"use_prev_bar_for_entries": True, "liquidate_on_end": False},
    )

    assert state.shares[0, 0] == pytest.approx(18.0)


@pytest.mark.parametrize(
    ("qty_round", "global_step", "expected"),
    [(None, 1.0, 12.0), (0.0, 1.0, 12.99), (10.0, 0.0, 10.0)],
)
def test_qty_round_none_preserves_global_and_zero_disables(
    qty_round, global_step, expected
) -> None:
    portfolio = compile_portfolio(
        [_shares_strategy("rounding", qty_round=qty_round)],
        _base_matrices(columns=1),
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "liquidate_on_end": False,
            "qty_round_step": global_step,
        },
    )

    assert state.shares[0, 0] == pytest.approx(expected)


def test_explicit_qty_round_always_truncates_while_none_keeps_python_mode() -> None:
    def run(qty_round: float | None) -> float:
        portfolio = compile_portfolio(
            [_shares_strategy("rounding", qty_round=qty_round)],
            _base_matrices(columns=1),
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000.0,
        )
        state = run_simulation(
            portfolio,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "liquidate_on_end": False,
                "qty_round_step": 10.0,
                "qty_round_mode": "ceil",
            },
        )
        return float(state.shares[0, 0])

    assert run(None) == 20.0
    assert run(10.0) == 10.0


def _price_round_portfolio(step: float | None):
    matrices = {
        "O": np.asarray([[10.05], [10.05]]),
        "H": np.asarray([[10.07], [10.07]]),
        "L": np.asarray([[10.03], [10.03]]),
        "C": np.asarray([[10.10], [10.10]]),
        "V": np.asarray([[1_000.0], [1_000.0]]),
        "entry": np.asarray([[True], [False]]),
        "limit": np.asarray([[10.04], [10.04]]),
        "Tick": np.asarray([[0.1], [0.1]]),
    }

    class Strategy:
        name = "price_round"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        qty_round = 0.0
        price_round = step
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "limit"
        entry_stop = None
        exit_rule = "0"

    return compile_portfolio(
        [Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )


def test_price_round_zero_preserves_raw_limit_and_positive_step_controls_touch() -> None:
    def run(step: float | None):
        return run_simulation(
            _price_round_portfolio(step),
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "liquidate_on_end": False,
                "working_orders_mode": "creation_time",
                "entry_order_days": 2,
                "rt_price_round_field": "Tick",
            },
        )

    disabled = run(0.0)
    rounded = run(0.1)
    inherited = run(None)

    assert bool(disabled.active[0, 0]) is True
    assert disabled.fill_price[0, 0] == pytest.approx(10.04)
    assert bool(rounded.active[0, 0]) is False
    assert bool(inherited.active[0, 0]) is False


@pytest.mark.parametrize(
    ("strategy_step", "expected_fill"),
    [(0.0, 10.04), (0.1, 10.0), (None, 9.9)],
)
def test_explicit_price_round_replaces_global_fill_round(
    strategy_step: float | None, expected_fill: float
) -> None:
    matrices = {
        "O": np.full((2, 1), 10.04),
        "H": np.full((2, 1), 10.04),
        "L": np.full((2, 1), 10.04),
        "C": np.full((2, 1), 10.04),
        "V": np.full((2, 1), 1_000.0),
        "entry": np.asarray([[True], [False]]),
    }
    strategy = AdvancedStrategy(
        name="trade_round",
        side="long",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
        price_round=strategy_step,
        entry_setup="entry",
        exit_rule="False",
    )
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "liquidate_on_end": False,
            "fill_price_round_step": 0.3,
        },
    )

    assert state.fill_price_exec[0, 0] == pytest.approx(expected_fill)


def test_dynamic_price_round_is_isolated_by_strategy_and_symbol() -> None:
    matrices = {
        "O": np.full((2, 2), 10.05),
        "H": np.full((2, 2), 10.07),
        "L": np.full((2, 2), 10.03),
        "C": np.full((2, 2), 10.10),
        "V": np.full((2, 2), 1_000.0),
        "entry": np.asarray([[True, True], [False, False]]),
        "limit": np.full((2, 2), 10.04),
        "PriceStep": np.asarray([[0.0, 0.1], [0.0, 0.1]]),
    }

    def strategy(name: str, symbol: str) -> AdvancedStrategy:
        return AdvancedStrategy(
            name=name,
            side="long",
            symbols=[symbol],
            max_positions=1,
            qty_type="shares",
            quantity=1.0,
            qty_round=0.0,
            price_round="PriceStep",
            entry_setup="entry",
            entry_limit="limit",
            exit_rule="0",
        )

    portfolio = compile_portfolio(
        [strategy("raw", "AAA"), strategy("rounded", "BBB")],
        matrices,
        symbols=["AAA", "BBB"],
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "liquidate_on_end": False,
            "working_orders_mode": "creation_time",
            "entry_order_days": 2,
        },
    )

    assert bool(state.active[0, 0]) is True
    assert bool(state.active[1, 1]) is False


def test_qty_round_keeps_existing_partial_exit_and_dust_semantics() -> None:
    matrices = _base_matrices(rows=3, columns=1)
    matrices["entry"] = np.asarray([[True], [False], [False]])
    matrices["exit"] = np.asarray([[False], [True], [False]])

    class Strategy:
        name = "partial"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 15.0
        qty_round = 10.0
        price_round = 0.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit"
        exit_qty = "0.25"

    portfolio = compile_portfolio(
        [Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"use_prev_bar_for_entries": False, "liquidate_on_end": False},
    )

    assert state.trades[0][0]["shares"] == pytest.approx(2.5)
    assert state.shares[0, 0] == pytest.approx(7.5)


def test_round_fields_reject_position_runtime_dependencies() -> None:
    with pytest.raises(ValueError, match="qty_round does not support runtime identifiers"):
        compile_portfolio(
            [_shares_strategy("runtime", qty_round="NetExp")],
            _base_matrices(columns=1),
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000.0,
        )


class _PythonRoundStrategy(PythonStrategy):
    name = "python_round"
    qty_type = "money"
    quantity = 1_000.0
    max_positions = 1

    def compile_entries(self, cache):
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[0] = True
        return entries

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


def test_round_fields_fail_closed_on_live_paths_and_run_for_python_strategies() -> None:
    config = PortfolioConfig(
        name="rounding",
        strategies=[
            StrategyConfig(
                name="rounding",
                entry_setup="O > 0",
                exit_rule="False",
                price_round=0,
            )
        ],
    )
    validation = validate_portfolio_config(config, live_safe=True)
    assert any("qty_round/price_round" in error for error in validation["errors"])

    # A Python strategy's QtyRound runs on the engine (the removed Python loop refused it).
    index = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-01", periods=3, freq="D"), ["AAA"]], names=["date", "symbol"]
    )
    frame = pd.DataFrame({"O": 30.0, "H": 31.0, "L": 29.0, "C": 30.0, "V": 1_000.0}, index=index)
    frame.attrs.update(
        account_model="usd_cash_equities", python_worker_boundary="diagnostic_in_process",
        instrument_metadata_by_symbol={"AAA": {"price_currency": "USD", "point_value": 1}},
    )
    shares = {}
    for qty_round in (None, 1.0):
        strategy = _PythonRoundStrategy()
        strategy.qty_round = qty_round
        result = run_backtest_protocol(strategy, frame, 100_000.0, options={"liquidate_on_end": True})
        shares[qty_round] = result["trades"][0]["shares"]
    assert shares == {None: pytest.approx(1_000.0 / 30.0), 1.0: 33.0}
