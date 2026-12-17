from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_nonshared_sleeves_reconstruct_independently_with_unequal_and_zero_allocations() -> None:
    prices = np.full((2, 2), 100.0, dtype=np.float64)
    entry_long = np.zeros((2, 2), dtype=bool)
    entry_short = np.zeros((2, 2), dtype=bool)
    entry_zero = np.zeros((2, 2), dtype=bool)
    entry_long[0, 0] = True
    entry_short[0, 1] = True
    entry_zero[0, 0] = True
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry_long": entry_long,
        "entry_short": entry_short,
        "entry_zero": entry_zero,
        "funding_rate": np.full_like(prices, 0.001),
    }

    class _Base:
        max_positions = 1
        qty_type = "shares"
        entry_limit = None
        entry_stop = None
        setup_score = "1"
        exit_rule = "0"

    class _Long(_Base):
        name = "long"
        side = "long"
        allocation = 0.7
        quantity = 2.0
        entry_setup = "entry_long"

    class _Short(_Base):
        name = "short"
        side = "short"
        allocation = 0.3
        quantity = 1.0
        entry_setup = "entry_short"

    class _Zero(_Base):
        name = "zero"
        side = "long"
        allocation = 0.0
        quantity = 1.0
        entry_setup = "entry_zero"

    portfolio = compile_portfolio(
            [_Long(), _Short(), _Zero()],
            matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000.0,
        )
    import pandas as pd
    portfolio.bar_dates = list(pd.date_range("2024-01-01", periods=2))
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "shared_cash": False,
            "allow_multi_strategy_same_symbol": True,
            "liquidate_on_end": False,
            "fee_model": "commission",
            "commission_fixed": 1.0,
            "accrue_funding": True,
            "account_interest_model": "balances_v1",
            "cash_interest_rate_annual": 0.252,
            "short_proceeds_interest_rate_annual": 0.126,
            "account_ledger_audit": True,
        },
    )

    assert state.cash_strat is not None
    assert state.active[0, 0]
    assert state.active[1, 1]
    # CASH-9 (owner 2026-10-02, RealTest job 640c6730): a sleeve's own cash no longer clips its
    # entries (the account's does), so the zero sleeve buys its share and its bucket goes negative
    assert state.active[2, 0] and state.shares[2, 0] == 1.0
    assert float(state.cash_strat[2]) < -100.0
    assert float(state.cash[0]) == pytest.approx(float(state.cash_strat.sum()))
    np.testing.assert_allclose(
        state.equity_curves[:, 0],
        state.equity_curves[:, 1:].sum(axis=1),
        atol=1e-9,
    )

    assert state.account_ledger_events is not None
    identities = [event.transition_id for event in state.account_ledger_events]
    assert any("owner:strategy:0" in identity and "component:fee" in identity for identity in identities)
    assert any("owner:strategy:1" in identity and "component:fee" in identity for identity in identities)
    assert any("owner:strategy:2" in identity and "component:fee" in identity for identity in identities)
    assert {event.component for event in state.account_ledger_events} >= {
        "trade_principal",
        "fee",
        "funding",
        "cash_interest_credit",
        "short_proceeds_interest_credit",
    }
