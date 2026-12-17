from __future__ import annotations

import hashlib
import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from datetime import datetime, timezone

from photontest.engine.driver_accounting import (
    AccountPolicy,
    AccountSnapshot,
    project_account_transition,
    reconcile_account_events,
)


def _round_trip(*, audit: bool, liquidate_on_end: bool = True):
    prices = np.asarray([[100.0], [110.0]], dtype=np.float64)
    entry = np.asarray([[True], [False]], dtype=bool)
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": entry,
    }

    class _Strategy:
        name = "ledger"
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 1.0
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
    return run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "liquidate_on_end": liquidate_on_end,
            "fee_model": "commission",
            "commission_fixed": 1.0,
            "account_ledger_audit": audit,
        },
    )


def test_trade_events_reconstruct_cash_and_pnl_without_double_booking() -> None:
    state = _round_trip(audit=True)
    assert state.account_ledger_events is not None
    reconciliation = reconcile_account_events(state.account_ledger_events)

    assert float(state.cash[0]) == pytest.approx(1_008.0)
    assert reconciliation.cash_delta == pytest.approx(8.0)
    assert reconciliation.pnl_delta == pytest.approx(8.0)
    assert reconciliation.cash_component_totals == {
        "trade_principal": pytest.approx(10.0),
        "fee": pytest.approx(-2.0),
    }
    assert reconciliation.pnl_component_totals == {
        "fee": pytest.approx(-2.0),
        "realized_pnl": pytest.approx(10.0),
    }
    assert reconciliation.position_mark_delta == pytest.approx(0.0)
    assert reconciliation.position_mark_component_totals == {
        "mark": pytest.approx(0.0)
    }
    assert state.account_ledger_evidence_hash == reconciliation.evidence_hash
    assert state.account_ledger_evidence_hash == _round_trip(
        audit=True
    ).account_ledger_evidence_hash

    projected = project_account_transition(
        AccountSnapshot(
            observed_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            free_cash=1_000.0,
            equity=1_000.0,
        ),
        state.account_ledger_events,
        AccountPolicy(),
    )
    assert projected.next_snapshot is not None
    assert projected.next_snapshot.equity == pytest.approx(
        float(state.equity_curves[-1, 0])
    )
    assert projected.next_snapshot.position_mark_value == pytest.approx(0.0)


def test_account_ledger_audit_is_behavior_inert_when_disabled() -> None:
    enabled = _round_trip(audit=True)
    disabled = _round_trip(audit=False)
    np.testing.assert_array_equal(enabled.equity_curves, disabled.equity_curves)
    digest = hashlib.sha256()
    digest.update(disabled.equity_curves.tobytes())
    digest.update(disabled.cash.tobytes())
    assert digest.hexdigest() == (
        "4c2f80acac37d167251a5b7458af7d4e336c910babc0beba23d18d693a95d3d9"
    )
    assert disabled.account_ledger_events is None
    assert disabled.account_ledger_evidence_hash is None


def test_open_position_repricing_projects_to_authoritative_engine_equity() -> None:
    state = _round_trip(audit=True, liquidate_on_end=False)
    assert state.account_ledger_events is not None
    projected = project_account_transition(
        AccountSnapshot(
            observed_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            free_cash=1_000.0,
            equity=1_000.0,
        ),
        state.account_ledger_events,
        AccountPolicy(),
    )
    assert projected.next_snapshot is not None
    assert projected.next_snapshot.free_cash == pytest.approx(899.0)
    assert projected.next_snapshot.position_mark_value == pytest.approx(110.0)
    assert projected.next_snapshot.equity == pytest.approx(
        float(state.equity_curves[-1, 0])
    )


def test_partial_exit_mark_events_reconcile_remaining_position() -> None:
    prices = np.full((3, 1), 100.0, dtype=np.float64)
    entry = np.asarray([[True], [False], [False]], dtype=bool)
    exit_signal = np.asarray([[False], [True], [False]], dtype=bool)
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(),
        "C": prices.copy(), "V": np.ones_like(prices),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": entry, "exit_signal": exit_signal,
    }

    class _Strategy:
        name = "partial_ledger"
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 2.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit_signal"

    state = run_simulation(
        compile_portfolio(
            [_Strategy()], matrices,
            options={"use_prev_bar_for_entries": False}, initial_capital=1_000.0,
        ),
        selector_mode="realtest",
        options={
            "liquidate_on_end": False,
            "exit_volume_participation": 0.5,
            "account_ledger_audit": True,
        },
    )
    assert state.account_ledger_events is not None
    projected = project_account_transition(
        AccountSnapshot(
            observed_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
            free_cash=1_000.0, equity=1_000.0,
        ),
        state.account_ledger_events,
        AccountPolicy(),
    )
    assert projected.next_snapshot is not None
    assert projected.next_snapshot.equity == pytest.approx(
        float(state.equity_curves[-1, 0])
    )
    assert projected.next_snapshot.position_mark_value == pytest.approx(
        float(state.equity_curves[-1, 0] - state.cash[0])
    )


def test_offsetting_external_flow_and_fee_remain_separate_events() -> None:
    prices = np.full((2, 1), 100.0, dtype=np.float64)
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": np.zeros_like(prices, dtype=bool),
        "cash_in_out": np.asarray([10.0, 0.0]),
        "fees_in_out": np.asarray([10.0, 0.0]),
    }

    class _NoTrade:
        name = "no_trade"
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    state = run_simulation(
        compile_portfolio(
            [_NoTrade()],
            matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000.0,
        ),
        selector_mode="realtest",
        options={
            "account_ledger_audit": True,
        },
    )
    assert state.account_ledger_events is not None
    reconciliation = reconcile_account_events(state.account_ledger_events)
    assert reconciliation.cash_delta == 0.0
    assert reconciliation.cash_component_totals == {
        "external_flow": 10.0,
        "external_fee": -10.0,
    }
    assert reconciliation.pnl_delta == -10.0


def test_separate_account_flow_split_sums_back_to_the_flow() -> None:
    # MM-9: 5000 over three accounts of 1000; an even split puts 1666.67 on each and the
    # accounts no longer add up to the cash, the remainder on the last one does
    prices = np.full((3, 1), 100.0, dtype=np.float64)
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": np.zeros_like(prices, dtype=bool),
        "cash_in_out": np.asarray([0.0, 5000.0, 0.0]),
    }

    def _no_trade(name: str):
        class _NoTrade:
            max_positions = 1
            side = "long"
            qty_type = "shares"
            quantity = 1.0
            entry_setup = "entry"
            setup_score = "1"
            entry_limit = None
            entry_stop = None
            exit_rule = "0"
        _NoTrade.name = name
        return _NoTrade()

    state = run_simulation(
        compile_portfolio(
            [_no_trade("a"), _no_trade("b"), _no_trade("c")],
            matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=3_000.0,
        ),
        selector_mode="realtest",
        options={"shared_cash": False},
    )
    assert float(state.cash[0]) == 8_000.0
    parts = [float(v) for v in state.cash_strat]
    assert parts[0] + parts[1] + parts[2] == 8_000.0
    assert parts[0] == parts[1] == 1_000.0 + 5_000.0 / 3.0
