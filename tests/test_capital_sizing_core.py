from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.capital_sizing import (
    capital_sizing_active,
    effective_capital,
    resolve_capital_sizing,
    validate_capital_factor,
    validate_fixed_sizing_capital,
)
from photontest.engine.options import validate_photon_options
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from tests.capital_sizing_golden_gen import economic_payload, run_scenario


_GOLDEN_PATH = Path(__file__).parent / "fixtures" / "capital_sizing_golden_baseline.json"


def _matrices(prices: list[float], *, symbols: int = 1) -> dict[str, np.ndarray]:
    close = np.repeat(np.asarray(prices, dtype=np.float64)[:, None], symbols, axis=1)
    entry = np.zeros_like(close, dtype=bool)
    entry[0, :] = True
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
    name: str = "s",
    *,
    quantity: float = 1.0,
    qty_final: str | None = None,
    max_positions: int = 1,
):
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup="entry",
        setup_score="1",
        exit_rule="0",
        max_positions=max_positions,
        qty_type="percent",
        quantity=quantity,
        qty_final=qty_final,
    )


def _raw_strategy(*, quantity: float, qty_final: str | None = None, qty_type: str = "percent"):
    class _Strategy:
        name = "s"
        side = "long"
        max_positions = 1
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    strategy = _Strategy()
    strategy.qty_type = qty_type
    strategy.quantity = quantity
    strategy.qty_final = qty_final
    return strategy


def _run_state(
    strategies,
    matrices: dict[str, np.ndarray],
    *,
    capital: float,
    options: dict | None = None,
    selector: str = "sequential",
):
    opts = {"use_prev_bar_for_entries": False, "liquidate_on_end": False}
    opts.update(options or {})
    portfolio = compile_portfolio(strategies, matrices, opts, initial_capital=capital)
    import pandas as pd
    portfolio.bar_dates = list(pd.date_range("2024-01-01", periods=len(matrices["C"])))
    return run_simulation(portfolio, selector_mode=selector, options=opts)


def test_capital_sizing_validators_and_pure_transform() -> None:
    assert validate_capital_factor(None) == 1.0
    assert validate_capital_factor(1.5) == 1.5
    assert validate_fixed_sizing_capital(None) is None
    assert validate_fixed_sizing_capital(25_000) == 25_000.0

    for invalid in (True, False, 0, -1, 10.01, math.inf, -math.inf, math.nan, "1.5"):
        with pytest.raises(ValueError):
            validate_capital_factor(invalid)
    for invalid in (True, False, 0, -1, math.inf, -math.inf, math.nan, "25000"):
        with pytest.raises(ValueError):
            validate_fixed_sizing_capital(invalid)

    assert resolve_capital_sizing({}) == (1.0, None)
    assert resolve_capital_sizing({"capital_factor": None}) == (1.0, None)
    assert resolve_capital_sizing({"fixed_sizing_capital": None}) == (1.0, None)
    assert resolve_capital_sizing({"capital_factor": 1.0, "fixed_sizing_capital": 25_000}) == (
        1.0,
        25_000.0,
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_capital_sizing({"capital_factor": 1.5, "fixed_sizing_capital": 25_000})

    assert capital_sizing_active(1.0, None) is False
    assert capital_sizing_active(1.5, None) is True
    assert capital_sizing_active(1.0, 25_000.0) is True
    assert effective_capital(10_000.0, 1.5, None) == 15_000.0
    assert effective_capital(10_000.0, 1.0, 25_000.0) == 25_000.0


def test_engine_options_normalize_and_validate_capital_sizing() -> None:
    defaults = validate_photon_options({}, strict=True)
    assert defaults["capital_factor"] == 1.0
    assert defaults["fixed_sizing_capital"] is None

    factor = validate_photon_options({"capital_factor": 1.5}, strict=True)
    assert factor["capital_factor"] == 1.5
    assert factor["fixed_sizing_capital"] is None

    fixed = validate_photon_options({"fixed_sizing_capital": 25_000}, strict=True)
    assert fixed["capital_factor"] == 1.0
    assert fixed["fixed_sizing_capital"] == 25_000.0

    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_photon_options(
            {"capital_factor": 1.5, "fixed_sizing_capital": 25_000}, strict=True
        )


@pytest.mark.parametrize("options", [None, {"capital_factor": 1.0}])
def test_default_capital_sizing_is_byte_identical_to_golden(options) -> None:
    baseline_text = _GOLDEN_PATH.read_text()
    baseline = json.loads(baseline_text)
    replay = {
        "baseline_commit": baseline["baseline_commit"],
        "results": economic_payload(run_scenario(options)),
    }
    assert json.dumps(replay, sort_keys=True, indent=1, default=str) == baseline_text


def test_factor_matches_larger_account_for_first_sizing_evaluation() -> None:
    scaled = _run_state(
        [_strategy()],
        _matrices([100.0, 100.0]),
        capital=50_000.0,
        options={"capital_factor": 2.0},
    )
    larger = _run_state(
        [_strategy()],
        _matrices([100.0, 100.0]),
        capital=100_000.0,
    )
    assert scaled.shares[0, 0] == larger.shares[0, 0] == 1_000.0


@pytest.mark.parametrize("shared_cash", [True, False])
def test_cash_allocation_base_does_not_reduce_active_entry_budget(
    shared_cash: bool,
) -> None:
    matrices = _matrices([100.0, 100.0, 100.0], symbols=2)
    matrices["entry"][:] = False
    matrices["entry"][0, 0] = True
    matrices["entry"][1, 1] = True
    options = {"alloc_base_mode": "cash", "shared_cash": shared_cash}

    factor = _run_state(
        [_strategy(quantity=0.5, max_positions=2)],
        matrices,
        capital=10_000.0,
        options={**options, "capital_factor": 1.5},
    )
    larger = _run_state(
        [_strategy(quantity=0.5, max_positions=2)],
        matrices,
        capital=15_000.0,
        options=options,
    )

    assert larger.shares[0, 1] == pytest.approx(37.5)
    assert factor.shares[0, 1] == pytest.approx(18.75)


def test_factor_recomputes_effective_capital_each_bar_and_compounds() -> None:
    matrices = _matrices([100.0, 110.0, 121.0], symbols=3)
    matrices["entry"][:] = False
    np.fill_diagonal(matrices["entry"], True)

    factor = _run_state(
        [_strategy(quantity=1.0, max_positions=3)],
        matrices,
        capital=10_000.0,
        options={"capital_factor": 1.5},
    )
    larger = _run_state(
        [_strategy(quantity=1.0, max_positions=3)],
        matrices,
        capital=15_000.0,
    )

    np.testing.assert_allclose(
        factor.shares[0],
        np.asarray([150.0, 750.0 / 110.0, 862.5 / 121.0]),
        rtol=0.0,
        atol=1e-10,
    )
    assert factor.equity_curves[-1, 0] == pytest.approx(13_225.0)
    assert larger.equity_curves[-1, 0] == pytest.approx(18_150.0)
    assert factor.equity_curves[-1, 0] / 10_000.0 != pytest.approx(
        larger.equity_curves[-1, 0] / 15_000.0
    )


@pytest.mark.parametrize("path", ["normal", "frozen", "qty_final"])
@pytest.mark.parametrize("enable_leverage", [False, True])
@pytest.mark.parametrize("allow_negative_free_cash", [False, True])
def test_active_sizing_budget_matrix(
    path: str,
    enable_leverage: bool,
    allow_negative_free_cash: bool,
) -> None:
    options = {
        "capital_factor": 1.5,
        "enable_leverage": enable_leverage,
        "max_leverage": 2.0,
        "allow_negative_free_cash": allow_negative_free_cash,
    }
    selector = "sequential"
    strategy = _raw_strategy(quantity=10.0)
    if path == "frozen":
        selector = "realtest"
        options.update({"working_orders_mode": "creation_time", "entry_order_days": 5})
    elif path == "qty_final":
        # QtyFinal is in QtyType units (SB-8): 5000 shares
        strategy = _raw_strategy(quantity=1.0, qty_final="5000", qty_type="shares")

    state = _run_state(
        [strategy],
        _matrices([100.0, 100.0]),
        capital=10_000.0,
        options=options,
        selector=selector,
    )

    expected_notional = (
        150_000.0
        if allow_negative_free_cash and path != "qty_final"
        else 500_000.0
        if allow_negative_free_cash
        else 30_000.0
        if enable_leverage
        else 15_000.0
    )
    assert state.shares[0, 0] * 100.0 == pytest.approx(expected_notional)
    assert state.cash[0] == pytest.approx(10_000.0 - expected_notional)


def test_interest_uses_raw_borrowed_cash_and_changes_later_sizing() -> None:
    matrices = _matrices([100.0, 110.0, 110.0, 110.0], symbols=2)
    matrices["entry"][:] = False
    matrices["entry"][0, 0] = True
    matrices["entry"][2, 1] = True
    base_options = {"capital_factor": 1.5, "account_ledger_audit": True}
    with_interest = _run_state(
        [_strategy(max_positions=2)],
        matrices,
        capital=10_000.0,
        options={
            **base_options,
            "account_interest_model": "balances_v1",
            "AccountType": "Margin",
            "MarginIntPct": 25.2,
        },
    )
    without_interest = _run_state(
        [_strategy(max_positions=2)],
        matrices,
        capital=10_000.0,
        options=base_options,
    )

    debit_events = [
        event
        for event in (with_interest.account_ledger_events or ())
        if event.component == "margin_interest_debit"
    ]
    assert debit_events
    assert debit_events[0].cash_delta == pytest.approx(-5000.0 * .252 / 365.25)
    assert with_interest.shares[0, 0] == pytest.approx(150.0)
    assert with_interest.shares[0, 1] < without_interest.shares[0, 1]
    assert with_interest.cash[0] < without_interest.cash[0]


def test_fixed_capital_is_split_once_across_nonshared_sleeves() -> None:
    state = _run_state(
        [_strategy("a"), _strategy("b")],
        _matrices([100.0, 100.0], symbols=2),
        capital=10_000.0,
        options={
            "fixed_sizing_capital": 12_000.0,
            "shared_cash": False,
            "allow_multi_strategy_same_symbol": True,
        },
    )

    assert float(np.sum(state.shares) * 100.0) == pytest.approx(12_000.0)
    assert state.cash_strat is not None
    np.testing.assert_allclose(state.cash_strat, np.asarray([-1_000.0, -1_000.0]))
    assert state.cash[0] == pytest.approx(-2_000.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_capital_budget_ignores_leverage_that_is_not_applied(bar_core) -> None:
    # QTY-6: enable_leverage scaled the capital budget even when leverage was not applied
    # (max_leverage <= 1 turns leverage off): 0.5 halved the 15,000 budget to 7,500.
    strategy = _raw_strategy(quantity=10.0)
    state = _run_state(
        [strategy],
        _matrices([100.0, 100.0]),
        capital=10_000.0,
        options={"capital_factor": 1.5, "enable_leverage": True, "max_leverage": 0.5, "bar_core": bar_core},
        selector="sequential",
    )
    assert state.shares[0, 0] * 100.0 == pytest.approx(15_000.0)
