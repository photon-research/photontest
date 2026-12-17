from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(prices: list[float], signal_bars: tuple[int, ...] = (0,)) -> dict[str, np.ndarray]:
    close = np.asarray(prices, dtype=np.float64)[:, None]
    entry = np.zeros_like(close, dtype=bool)
    entry[list(signal_bars), 0] = True
    return {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close.copy(),
        "V": np.full_like(close, 1e9),
        "is_in_universe": np.ones_like(close, dtype=bool),
        "entry": entry,
    }


def _strategy(
    *,
    quantity: float = 1.0,
    qty_type: str = "percent",
    exit_rule: str = "0",
    exit_qty: str | None = None,
    exit_stop: str | None = None,
    quantity_expr: str | None = None,
    setup_skip: str | None = None,
    max_pyramid: int = 0,
) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="s",
        side="long",
        entry_setup="entry",
        setup_score="1",
        exit_rule=exit_rule,
        exit_qty=exit_qty,
        exit_stop=exit_stop,
        quantity_expr=quantity_expr,
        setup_skip=setup_skip,
        max_positions=1,
        qty_type=qty_type,
        quantity=quantity,
        allow_pyramid=max_pyramid > 0,
        max_pyramid=max_pyramid,
    )


def _run(
    strategy: AdvancedStrategy,
    matrices: dict[str, np.ndarray],
    *,
    capital: float = 100.0,
    options: dict | None = None,
    selector: str = "sequential",
):
    opts = {
        "use_prev_bar_for_entries": False,
        "liquidate_on_end": False,
        "allow_negative_free_cash": True,
    }
    opts.update(options or {})
    portfolio = compile_portfolio([strategy], matrices, opts, initial_capital=capital)
    return run_simulation(portfolio, selector_mode=selector, options=opts)


@pytest.mark.parametrize("exit_rule_time", ["next_open", "this_close"])
def test_exit_rule_context_reads_effective_equity(exit_rule_time: str) -> None:
    strategy = _strategy(
        quantity=1.0,
        qty_type="shares",
        exit_rule="Equity > 150",
    )
    inactive = _run(
        strategy,
        _matrices([100.0, 100.0, 100.0]),
        options={"exit_time": exit_rule_time},
    )
    active = _run(
        strategy,
        _matrices([100.0, 100.0, 100.0]),
        options={"capital_factor": 2.0, "exit_time": exit_rule_time},
    )

    assert not inactive.trades[0]
    assert active.trades[0]


def test_exit_quantity_context_reads_effective_equity() -> None:
    matrices = _matrices([10.0, 10.0])
    matrices["exit"] = np.asarray([[False], [True]], dtype=bool)
    strategy = _strategy(
        quantity=10.0,
        qty_type="shares",
        exit_rule="exit",
        exit_qty="Equity / 200",
    )
    inactive = _run(
        strategy,
        matrices,
        capital=100.0,
        options={"exit_time": "this_close"},
    )
    active = _run(
        strategy,
        matrices,
        capital=100.0,
        options={"capital_factor": 2.0, "exit_time": "this_close"},
    )

    assert inactive.shares[0, 0] == pytest.approx(5.0)
    assert active.shares[0, 0] == pytest.approx(0.0)


def test_early_intrabar_exit_price_context_is_a_refused_look_ahead_path() -> None:
    # exit_before_alloc ran intrabar exits before the opening allocation (Wave Q4: refused).
    matrices = _matrices([100.0, 100.0, 100.0])
    strategy = _strategy(quantity=1.0, qty_type="shares", exit_stop="Equity / 2")
    with pytest.raises(ValueError, match="Look-ahead options are refused"):
        _run(strategy, matrices, options={"exit_order_expr_timing": "current_bar", "exit_before_alloc": True})


@pytest.mark.parametrize(
    "sizing_options",
    [{"capital_factor": 2.0}, {"fixed_sizing_capital": 800.0}],
)
@pytest.mark.parametrize("use_prev_close", [False, True])
def test_setupskip_matches_effective_size(
    sizing_options: dict, use_prev_close: bool
) -> None:
    prices = np.asarray([[100.0, 10.0], [300.0, 10.0]], dtype=np.float64)
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1e9),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "hold_entry": np.asarray([[True, False], [False, False]], dtype=bool),
        "gate_entry": np.asarray([[False, False], [False, True]], dtype=bool),
    }
    hold = AdvancedStrategy(
        name="hold",
        side="long",
        entry_setup="hold_entry",
        setup_score="1",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=3.0,
    )
    gate = AdvancedStrategy(
        name="gate",
        side="long",
        entry_setup="gate_entry",
        setup_score="1",
        setup_skip="NetExp > 1.0",
        exit_rule="0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    def run(capital: float, extra: dict):
        opts = {
            "use_prev_bar_for_entries": False,
            "setupskip_uses_prev_close_equity": use_prev_close,
            "allow_negative_free_cash": True,
            **extra,
        }
        portfolio = compile_portfolio([hold, gate], matrices, opts, initial_capital=capital)
        return run_simulation(portfolio, selector_mode="sequential", options=opts)

    active = run(400.0, sizing_options)
    # A3: SetupSkip NetExp divides by the decision close's (effective) equity, 2 x 400 = 800 or the fixed 800, with
    # or without setupskip_uses_prev_close_equity: the 800 account whose previous close is 800
    reference_capital = 800.0
    effective_size = run(reference_capital, {})
    assert bool(active.active[1, 1]) == bool(effective_size.active[1, 1])


@pytest.mark.parametrize(
    "sizing_options",
    [{"capital_factor": 1.5}, {"fixed_sizing_capital": 15_000.0}],
)
def test_pyramid_uses_effective_budget_past_raw_cash(sizing_options: dict) -> None:
    state = _run(
        _strategy(quantity=0.5, max_pyramid=1),
        _matrices([100.0, 100.0, 100.0], signal_bars=(0, 1)),
        capital=10_000.0,
        options={**sizing_options, "allow_negative_free_cash": False},
    )

    assert state.shares[0, 0] == pytest.approx(150.0)
    assert state.cash[0] == pytest.approx(-5_000.0)


@pytest.mark.parametrize("qty_type,quantity", [("percent", 1.0), ("shares", 5.0), ("money", 500.0)])
def test_ruin_guard_blocks_all_normal_entry_quantity_types(qty_type: str, quantity: float) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = _run(
            _strategy(quantity=quantity, qty_type=qty_type),
            _matrices([100.0, 100.0], signal_bars=(0, 1)),
            capital=0.0,
            options={"capital_factor": 2.0},
        )

    assert state.shares[0, 0] == 0.0
    ruin_warnings = [w for w in caught if "capital_sizing_equity_nonpositive" in str(w.message)]
    assert len(ruin_warnings) == 1


def test_ruin_guard_is_absent_when_capital_sizing_is_inactive() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = _run(
            _strategy(quantity=5.0, qty_type="shares"),
            _matrices([100.0, 100.0]),
            capital=0.0,
        )

    assert state.shares[0, 0] == pytest.approx(5.0)
    assert not [w for w in caught if "capital_sizing_equity_nonpositive" in str(w.message)]


def test_ruin_guard_blocks_frozen_creation_time_entry() -> None:
    with pytest.warns(UserWarning, match="capital_sizing_equity_nonpositive"):
        state = _run(
            _strategy(quantity=5.0, qty_type="shares"),
            _matrices([100.0, 100.0]),
            capital=0.0,
            options={
                "capital_factor": 2.0,
                "working_orders_mode": "creation_time",
                "entry_order_days": 5,
            },
            selector="realtest",
        )

    assert state.shares[0, 0] == 0.0


def test_ruin_guard_blocks_pyramid_add_but_permits_exit() -> None:
    strategy = _strategy(
        quantity=2.0,
        qty_type="shares",
        exit_rule="Equity < 0",
        max_pyramid=1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = _run(
            strategy,
            _matrices([100.0, 1.0, 1.0], signal_bars=(0, 1)),
            capital=100.0,
            options={"capital_factor": 2.0, "exit_time": "this_close"},
        )

    assert state.trades[0]
    assert state.trades[0][0]["shares"] == pytest.approx(2.0)
    assert state.trades[0][0]["exit_kind"] == "market"
    ruin_warnings = [w for w in caught if "capital_sizing_equity_nonpositive" in str(w.message)]
    assert len(ruin_warnings) == 1


def test_cash_runtime_constant_stays_raw() -> None:
    inactive = _run(
        _strategy(quantity=1.0, qty_type="shares", quantity_expr="Cash / 100"),
        _matrices([100.0, 100.0]),
        capital=1_000.0,
    )
    active = _run(
        _strategy(quantity=1.0, qty_type="shares", quantity_expr="Cash / 100"),
        _matrices([100.0, 100.0]),
        capital=1_000.0,
        options={"capital_factor": 2.0},
    )

    assert active.shares[0, 0] == inactive.shares[0, 0] == pytest.approx(10.0)


def test_strategy_equity_runtime_constant_stays_raw() -> None:
    state = _run(
        _strategy(
            quantity=1.0,
            qty_type="shares",
            exit_rule="StrategyEquity > 1500",
        ),
        _matrices([100.0, 100.0, 100.0]),
        capital=1_000.0,
        options={"capital_factor": 2.0, "exit_time": "this_close"},
    )

    assert not state.trades[0]


def test_active_sizing_does_not_mutate_authoritative_strategy_equities() -> None:
    prev_close_matrices = _matrices([100.0, 100.0], signal_bars=(1,))
    prev_close_state = _run(
        _strategy(quantity=0.5),
        prev_close_matrices,
        capital=1_000.0,
        options={
            "capital_factor": 2.0,
            "alloc_uses_prev_close_equity": True,
        },
    )
    assert prev_close_state.shares[0, 0] == pytest.approx(10.0)
    assert prev_close_state.equity_curves[0, 1] == pytest.approx(1_000.0)


def test_absolute_dollar_caps_remain_raw() -> None:
    max_invested = _run(
        _strategy(quantity=0.4),
        _matrices([100.0, 100.0]),
        capital=1_000.0,
        options={"capital_factor": 2.0, "max_invested": 500.0},
    )
    min_free_cash = _run(
        _strategy(quantity=0.75),
        _matrices([100.0, 100.0]),
        capital=1_000.0,
        options={"capital_factor": 2.0, "min_free_cash": 100.0},
    )

    assert max_invested.shares[0, 0] == 0.0
    assert min_free_cash.shares[0, 0] == 0.0


@pytest.mark.parametrize(
    "allocation_options",
    [{}, {"alloc_base_mode": "cash"}, {"alloc_uses_prev_close_equity": True}],
)
def test_fixed_capital_tracks_k_across_allocation_bases(allocation_options: dict) -> None:
    state = _run(
        _strategy(quantity=1.0),
        _matrices([100.0, 100.0]),
        capital=10_000.0,
        options={"fixed_sizing_capital": 12_000.0, **allocation_options},
    )

    assert state.shares[0, 0] * 100.0 == pytest.approx(12_000.0)


def test_weight_exposure_cap_scales_with_effective_equity() -> None:
    strategy = _strategy(quantity=150.0, qty_type="shares")
    active = _run(
        strategy,
        _matrices([100.0, 100.0]),
        capital=10_000.0,
        options={
            "capital_factor": 1.5,
            "allow_negative_free_cash": False,
            "exposure_mode": "weight",
            "max_long_net_exposure": 1.0,
        },
    )
    effective_size = _run(
        strategy,
        _matrices([100.0, 100.0]),
        capital=15_000.0,
        options={
            "allow_negative_free_cash": False,
            "exposure_mode": "weight",
            "max_long_net_exposure": 1.0,
        },
    )

    assert active.shares[0, 0] == effective_size.shares[0, 0] == pytest.approx(150.0)


def test_fixed_capital_drives_rebalance_target() -> None:
    prices = np.tile(np.asarray([[50.0, 150.0]], dtype=np.float64), (3, 1))
    entry = np.zeros_like(prices, dtype=bool)
    entry[0, :] = True
    matrices = {
        "O": prices.copy(),
        "H": prices + 0.01,
        "L": prices - 0.01,
        "C": prices.copy(),
        "V": np.full_like(prices, 1e9),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": entry,
    }
    strategy = _strategy(quantity=100.0, qty_type="shares")
    strategy.max_positions = 2
    opts = {
        "use_prev_bar_for_entries": False,
        "liquidate_on_end": False,
        "allow_negative_free_cash": True,
        "fixed_sizing_capital": 10_000.0,
        "rebalance_mode": "threshold",
        "rebalance_threshold_pct": 0.0,
        "rebalance_target_weights": {"s": 0.2},
    }
    portfolio = compile_portfolio([strategy], matrices, opts, initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="sequential", options=opts)
    trims = [trade for trade in state.trades[0] if trade["exit_kind"] == "rebalance_trim"]

    assert {int(trade["symbol_idx"]) for trade in trims} == {0, 1}
    assert state.shares[0, 0] == pytest.approx(20.0)
    assert state.shares[0, 1] == pytest.approx(1_000.0 / 150.0)
