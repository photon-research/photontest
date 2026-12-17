from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_non_shared_cash_interest_is_isolated_and_reconciles_to_portfolio_cash() -> None:
    days = 4
    prices = np.full((days, 1), 100.0, dtype=np.float64)
    entry = np.zeros((days, 1), dtype=bool)
    entry[0, 0] = True
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((days, 1), dtype=bool),
        "entry": entry,
    }

    class _Strategy:
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

        def __init__(self, name: str) -> None:
            self.name = name

    portfolio = compile_portfolio(
        [_Strategy("a"), _Strategy("b")],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    portfolio.bar_dates = [
        datetime(2026, 7, 10, tzinfo=timezone.utc),
        datetime(2026, 7, 13, tzinfo=timezone.utc),
        datetime(2026, 7, 14, tzinfo=timezone.utc),
        datetime(2026, 7, 15, tzinfo=timezone.utc),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = run_simulation(
            portfolio,
            selector_mode="realtest",
            options={
                "liquidate_on_end": True,
                "shared_cash": False,
                "allow_multi_strategy_same_symbol": True,
                "account_interest_model": "balances_v1",
                "account_ledger_audit": True,
                "CashIntPct": 25.2,
            },
        )
    assert not any("side2 degraded" in str(item.message) for item in caught)

    expected_sleeve_cash = 500.0 + 400.0 * ((1 + .252 * 3 / 365.25) * (1 + .252 / 365.25)**2 - 1)
    assert state.cash_strat is not None
    np.testing.assert_allclose(
        state.cash_strat,
        np.asarray([expected_sleeve_cash, expected_sleeve_cash]),
        atol=1e-9,
    )
    assert float(state.cash[0]) == pytest.approx(float(state.cash_strat.sum()), abs=1e-9)
    assert state.ledger_component_totals == {
        "cash_interest_credit": pytest.approx(
            800.0 * ((1 + .252 * 3 / 365.25) * (1 + .252 / 365.25)**2 - 1),
            abs=1e-9,
        )
    }
    assert state.account_ledger_events is not None
    assert sum(event.cash_delta for event in state.account_ledger_events) == pytest.approx(
        sum(state.ledger_component_totals.values())
    )
    assert {event.component for event in state.account_ledger_events} == {
        "cash_interest_credit",
        "mark",
        "trade_principal",
    }
    assert state.account_ledger_evidence_hash is not None
    assert len(state.account_ledger_evidence_hash) == 64
    credit_events = [
        event
        for event in state.account_ledger_events
        if event.component == "cash_interest_credit"
    ]
    assert len(credit_events) == 6
    assert sorted({event.observed_at for event in credit_events}) == portfolio.bar_dates[1:]


def test_margin_interest_compounds_only_on_borrowed_cash() -> None:
    days = 4
    prices = np.full((days, 1), 100.0, dtype=np.float64)
    entry = np.zeros((days, 1), dtype=bool)
    entry[0, 0] = True
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((days, 1), dtype=bool),
        "entry": entry,
    }

    class _Strategy:
        name = "margin"
        max_positions = 1
        side = "long"
        qty_type = "percent"
        quantity = 2.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [_Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    portfolio.bar_dates = [datetime(2026, 7, 10 + i, tzinfo=timezone.utc) for i in range(days)]
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "liquidate_on_end": False,
            "allow_negative_free_cash": True,
            "account_interest_model": "balances_v1",
            "AccountType": "Margin",
            "MarginIntPct": 25.2,
        },
    )

    expected_debit = 1_000.0 * ((1 + .252 / 365.25)**3 - 1)
    assert float(state.cash[0]) == pytest.approx(-1_000.0 - expected_debit, abs=1e-9)
    assert float(state.equity_curves[-1, 0]) == pytest.approx(
        1_000.0 - expected_debit,
        abs=1e-9,
    )
    assert state.ledger_component_totals == {
        "margin_interest_debit": pytest.approx(-expected_debit, abs=1e-9)
    }
    assert state.account_ledger_events is None
    assert state.account_ledger_evidence_hash is None


def test_segregated_short_proceeds_are_removed_before_borrowed_cash_is_measured() -> None:
    days = 2
    prices = np.full((days, 2), 100.0, dtype=np.float64)
    entry_long = np.zeros((days, 2), dtype=bool)
    entry_short = np.zeros((days, 2), dtype=bool)
    entry_long[0, 0] = True
    entry_short[0, 1] = True
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((days, 2), dtype=bool),
        "entry_long": entry_long,
        "entry_short": entry_short,
    }

    class _Long:
        name = "long"
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 2.0
        entry_setup = "entry_long"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    class _Short:
        name = "short"
        max_positions = 1
        side = "short"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry_short"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [_Long(), _Short()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    portfolio.bar_dates = [datetime(2026, 7, 10 + i, tzinfo=timezone.utc) for i in range(days)]
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "liquidate_on_end": False,
            "allow_negative_free_cash": True,
            "account_interest_model": "balances_v1",
            "AccountType": "Margin",
            "MarginIntPct": 25.2,
        },
    )

    expected_debit = 100.0 * .252 / 365.25
    assert float(state.equity_curves[-1, 0]) == pytest.approx(
        100.0 - expected_debit,
        abs=1e-9,
    )
    assert state.ledger_component_totals == {
        "margin_interest_debit": pytest.approx(-expected_debit, abs=1e-9)
    }


def test_active_short_with_invalid_mark_still_fails_valuation() -> None:
    """E5 (094ea761) settles terminal gaps; an interior short mark still fails valuation."""
    prices = np.asarray([[100.0], [float("nan")], [100.0]], dtype=np.float64)
    entry = np.asarray([[True], [False], [False]], dtype=bool)
    bar = np.full((3, 1), 100.0)  # G4: only the close is missing (a wholly missing bar is a carried gap)
    matrices = {
        "O": bar.copy(), "H": bar.copy(), "L": bar.copy(),
        "C": prices.copy(), "is_in_universe": np.ones((3, 1), dtype=bool),
        "entry": entry,
    }

    class _Short:
        name = "short_invalid_mark"
        max_positions = 1
        side = "short"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [_Short()], matrices,
        options={"use_prev_bar_for_entries": False}, initial_capital=1_000.0,
    )
    portfolio.bar_dates = [datetime(2026, 7, 10 + i, tzinfo=timezone.utc) for i in range(3)]
    with pytest.raises(ValueError, match="non-finite/<=0 close"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={
                "liquidate_on_end": False,
                "account_interest_model": "balances_v1",
                "ShortLoanIntPct": 25.2,
            },
        )


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_active_short_with_invalid_mark_charges_entry_basis_in_warn_mode(bar_core) -> None:
    # The native entry-price interest basis remains known even when a later mark is missing.
    prices = np.asarray([[100.0], [float("nan")], [100.0]], dtype=np.float64)
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(),
        "C": prices.copy(), "is_in_universe": np.ones((3, 1), dtype=bool),
        "entry": np.asarray([[True], [False], [False]], dtype=bool),
    }

    class _Short:
        name = "short_invalid_mark"
        max_positions = 1
        side = "short"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    portfolio = compile_portfolio(
        [_Short()], matrices,
        options={"use_prev_bar_for_entries": False}, initial_capital=1_000.0,
    )
    portfolio.bar_dates = [datetime(2026, 7, 10 + i, tzinfo=timezone.utc) for i in range(3)]
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={"liquidate_on_end": False, "account_interest_model": "balances_v1",
                 "ShortLoanIntPct": 25.2, "data_validation_mode": "warn", "bar_core": bar_core},
    )
    assert np.all(np.isfinite(state.equity_curves))
    assert bool(state.active[0, 0])

    assert state.ledger_component_totals["short_borrow_debit"] == pytest.approx(-100 * .252 * 2 / 365.25)
