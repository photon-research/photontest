from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from photontest.engine.driver_accounting import (
    AccountPolicy,
    AccountSnapshot,
    AccountInterestPolicy,
    AccountInterestSnapshot,
    AccountLedgerEvent,
    MaintenancePolicy,
    MaintenanceCandidate,
    MaintenanceSnapshot,
    calculate_interest_transition,
    project_account_transition,
    evaluate_maintenance,
    reconcile_account_events,
)


def test_canonical_transition_projects_balances_and_identity_residuals() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    snapshot = AccountSnapshot(
        observed_at=at,
        free_cash=1_000.0,
        segregated_short_proceeds=200.0,
        position_mark_value=500.0,
        accrued_pnl=20.0,
        equity=1_700.0,
        provenance="simulation_state",
    )
    transition = project_account_transition(
        snapshot,
        (
            AccountLedgerEvent("flow", at, "external_flow", cash_delta=100.0),
            AccountLedgerEvent("fee", at, "fee", cash_delta=-2.0, pnl_delta=-2.0),
        ),
        AccountPolicy(),
    )

    assert transition.next_snapshot is not None
    assert transition.next_snapshot.free_cash == pytest.approx(1_098.0)
    assert transition.next_snapshot.equity == pytest.approx(1_798.0)
    assert transition.reconciliation is not None
    assert transition.reconciliation.cash_identity_residual == pytest.approx(0.0)
    assert transition.reconciliation.equity_identity_residual == pytest.approx(0.0)
    assert transition.warnings == transition.violations == ()


def test_canonical_transition_scales_and_commuting_events_preserve_projection() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    base = AccountSnapshot(observed_at=at, free_cash=100.0, equity=100.0)
    events = (
        AccountLedgerEvent("a", at, "external_flow", cash_delta=4.0),
        AccountLedgerEvent("b", at, "fee", cash_delta=-1.0, pnl_delta=-1.0),
    )
    forward = project_account_transition(base, events, AccountPolicy())
    reverse = project_account_transition(base, tuple(reversed(events)), AccountPolicy())
    scaled = project_account_transition(
        AccountSnapshot(observed_at=at, free_cash=1_000.0, equity=1_000.0),
        tuple(
            AccountLedgerEvent(
                event.transition_id,
                event.observed_at,
                event.component,
                event.cash_delta * 10.0,
                event.pnl_delta * 10.0,
            )
            for event in events
        ),
        AccountPolicy(),
    )

    assert forward.next_snapshot == reverse.next_snapshot
    assert scaled.next_snapshot is not None and forward.next_snapshot is not None
    assert scaled.next_snapshot.free_cash == pytest.approx(
        forward.next_snapshot.free_cash * 10.0
    )


def test_cash_bucket_changes_projection_and_evidence_identity() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    base = AccountSnapshot(observed_at=at, free_cash=100.0, equity=100.0)
    free = project_account_transition(
        base,
        (AccountLedgerEvent("credit", at, "external_flow", cash_delta=10.0),),
        AccountPolicy(),
    )
    segregated = project_account_transition(
        base,
        (
            AccountLedgerEvent(
                "credit", at, "external_flow", cash_delta=10.0,
                cash_bucket="segregated_short_proceeds",
            ),
        ),
        AccountPolicy(),
    )
    assert free.next_snapshot != segregated.next_snapshot
    assert free.reconciliation is not None and segregated.reconciliation is not None
    assert free.reconciliation.evidence_hash != segregated.reconciliation.evidence_hash


def test_events_cannot_predate_authoritative_snapshot() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="cannot predate"):
        project_account_transition(
            AccountSnapshot(observed_at=at, free_cash=100.0, equity=100.0),
            (
                AccountLedgerEvent(
                    "past", at - timedelta(seconds=1), "external_flow", 1.0
                ),
            ),
            AccountPolicy(),
        )


def test_trade_principal_converts_cash_to_mark_without_destroying_equity() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    opened = project_account_transition(
        AccountSnapshot(observed_at=at, free_cash=1_000.0, equity=1_000.0),
        (
            AccountLedgerEvent(
                "buy", at, "trade_principal", cash_delta=-1_000.0,
                position_mark_delta=1_000.0,
            ),
        ),
        AccountPolicy(),
    )
    assert opened.next_snapshot is not None
    assert opened.next_snapshot.free_cash == pytest.approx(0.0)
    assert opened.next_snapshot.position_mark_value == pytest.approx(1_000.0)
    assert opened.next_snapshot.equity == pytest.approx(1_000.0)

    closed = project_account_transition(
        opened.next_snapshot,
        (
            AccountLedgerEvent(
                "sell", at + timedelta(days=1), "trade_principal",
                cash_delta=1_025.0, pnl_delta=25.0,
                position_mark_delta=-1_000.0,
            ),
        ),
        AccountPolicy(),
    )
    assert closed.next_snapshot is not None
    assert closed.next_snapshot.free_cash == pytest.approx(1_025.0)
    assert closed.next_snapshot.position_mark_value == pytest.approx(0.0)
    assert closed.next_snapshot.equity == pytest.approx(1_025.0)
    assert closed.reconciliation is not None
    assert closed.reconciliation.equity_identity_residual == pytest.approx(0.0)


def test_account_policy_names_processed_bar_calendar_and_timing() -> None:
    policy = AccountPolicy()
    assert policy.period_convention == "per_processed_bar"
    assert policy.non_trading_gap_policy == "no_extra_accrual"
    assert policy.event_timing == "after_fills_and_marks"
    assert policy.model_version == "account_ledger_v1"


def test_unknown_account_policy_fails_closed() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="unsupported account policy"):
        project_account_transition(
            AccountSnapshot(observed_at=at),
            (),
            AccountPolicy(account_type="mystery"),  # type: ignore[arg-type]
        )


def test_positive_free_cash_earns_a_classified_credit() -> None:
    transition = calculate_interest_transition(
        AccountInterestSnapshot(free_cash=1_000.0),
        AccountInterestPolicy(
            periods_per_year=252.0,
            cash_credit_rate_annual=0.252,
        ),
    )

    assert transition.cash_delta == pytest.approx(1.0)
    assert transition.component_totals == {"cash_interest_credit": pytest.approx(1.0)}


def test_borrowed_cash_pays_a_classified_margin_debit() -> None:
    transition = calculate_interest_transition(
        AccountInterestSnapshot(borrowed_cash=2_000.0),
        AccountInterestPolicy(
            periods_per_year=252.0,
            margin_debit_rate_annual=0.126,
        ),
    )

    assert transition.cash_delta == pytest.approx(-1.0)
    assert transition.component_totals == {"margin_interest_debit": pytest.approx(-1.0)}


def test_short_notional_pays_borrow_and_short_proceeds_earn_separate_interest() -> None:
    transition = calculate_interest_transition(
        AccountInterestSnapshot(
            short_notional=3_000.0,
            short_proceeds=2_000.0,
        ),
        AccountInterestPolicy(
            periods_per_year=252.0,
            short_borrow_debit_rate_annual=0.084,
            short_proceeds_credit_rate_annual=0.126,
        ),
    )

    assert transition.cash_delta == pytest.approx(0.0)
    assert transition.component_totals == {
        "short_borrow_debit": pytest.approx(-1.0),
        "short_proceeds_interest_credit": pytest.approx(1.0),
    }


def test_legacy_long_financing_basis_is_explicit() -> None:
    transition = calculate_interest_transition(
        AccountInterestSnapshot(
            borrowed_cash=100.0,
            long_notional=1_000.0,
        ),
        AccountInterestPolicy(
            periods_per_year=252.0,
            margin_debit_rate_annual=0.252,
            margin_debit_basis="long_notional",
        ),
    )

    assert transition.component_totals == {"margin_interest_debit": pytest.approx(-1.0)}


def test_unknown_margin_basis_fails_closed() -> None:
    with pytest.raises(ValueError, match="margin_debit_basis"):
        calculate_interest_transition(
            AccountInterestSnapshot(borrowed_cash=100.0),
            AccountInterestPolicy(margin_debit_basis="mystery"),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "policy",
    [
        AccountInterestPolicy(periods_per_year=0.0),
        AccountInterestPolicy(periods_per_year=float("nan")),
        AccountInterestPolicy(cash_credit_rate_annual=-0.01),
        AccountInterestPolicy(margin_debit_rate_annual=float("inf")),
    ],
)
def test_invalid_interest_policy_fails_closed(policy: AccountInterestPolicy) -> None:
    with pytest.raises(ValueError, match="interest policy"):
        calculate_interest_transition(AccountInterestSnapshot(free_cash=100.0), policy)


@pytest.mark.parametrize(
    "snapshot",
    [
        AccountInterestSnapshot(free_cash=float("nan")),
        AccountInterestSnapshot(borrowed_cash=float("inf")),
        AccountInterestSnapshot(short_notional=-1.0),
        AccountInterestSnapshot(short_proceeds=-1.0),
    ],
)
def test_invalid_interest_balances_fail_closed(
    snapshot: AccountInterestSnapshot,
) -> None:
    with pytest.raises(ValueError, match="non-negative balances"):
        calculate_interest_transition(snapshot, AccountInterestPolicy())


@pytest.mark.parametrize(
    ("equity", "requirement", "status", "deficit", "reasons"),
    [
        (100.0, 100.0, "satisfied", 0.0, ()),
        (100.01, 100.0, "satisfied", 0.0, ()),
        (99.0, 100.0, "breach_warn_only", 1.0, ("maintenance_deficit",)),
        (-1.0, 100.0, "breach_warn_only", 101.0, ("negative_equity", "maintenance_deficit")),
    ],
)
def test_warn_only_maintenance_decision_is_exact_and_non_mutating(
    equity: float,
    requirement: float,
    status: str,
    deficit: float,
    reasons: tuple[str, ...],
) -> None:
    decision = evaluate_maintenance(
        MaintenanceSnapshot(observed_at=17, equity=equity, requirement=requirement),
        MaintenancePolicy(),
    )

    assert decision.status == status
    assert decision.observed_at == 17
    assert decision.equity == equity
    assert decision.requirement == requirement
    assert decision.deficit == pytest.approx(deficit)
    assert decision.ordering_policy == "none"
    assert decision.proposed_actions == ()
    assert decision.reason_codes == reasons


@pytest.mark.parametrize(
    ("equity", "requirement"),
    [(float("nan"), 1.0), (1.0, float("nan")), (float("inf"), 1.0), (1.0, -1.0)],
)
def test_maintenance_refuses_invalid_account_facts(
    equity: float, requirement: float
) -> None:
    with pytest.raises(ValueError, match="maintenance"):
        evaluate_maintenance(
            MaintenanceSnapshot(
                observed_at=0,
                equity=equity,
                requirement=requirement,
            ),
            MaintenancePolicy(),
        )


def test_conservative_maintenance_proposals_are_stable_and_stop_after_relief() -> None:
    candidates = (
        MaintenanceCandidate(
            strategy_index=1,
            symbol_index=0,
            available_quantity=2.0,
            maintenance_relief=60.0,
            estimated_liquidation_cost=2.0,
        ),
        MaintenanceCandidate(
            strategy_index=0,
            symbol_index=1,
            available_quantity=3.0,
            maintenance_relief=60.0,
            estimated_liquidation_cost=2.0,
        ),
        MaintenanceCandidate(
            strategy_index=0,
            symbol_index=0,
            available_quantity=1.0,
            maintenance_relief=40.0,
            estimated_liquidation_cost=4.0,
        ),
    )

    decision = evaluate_maintenance(
        MaintenanceSnapshot(
            observed_at=9,
            equity=100.0,
            requirement=200.0,
            candidates=candidates,
        ),
        MaintenancePolicy(
            mode="propose_conservative",
            ordering_policy="relief_per_cost_desc",
        ),
    )

    assert decision.status == "actions_proposed"
    assert [
        (action.strategy_index, action.symbol_index)
        for action in decision.proposed_actions
    ] == [(0, 1), (1, 0)]
    assert all(action.reduction_only for action in decision.proposed_actions)
    assert sum(action.maintenance_relief for action in decision.proposed_actions) >= 100.0


def test_conservative_maintenance_reports_when_no_action_can_restore() -> None:
    decision = evaluate_maintenance(
        MaintenanceSnapshot(observed_at=3, equity=0.0, requirement=10.0),
        MaintenancePolicy(
            mode="propose_conservative",
            ordering_policy="relief_per_cost_desc",
        ),
    )

    assert decision.status == "unrestorable"
    assert decision.proposed_actions == ()
    assert decision.reason_codes == ("maintenance_deficit", "no_restoring_action")


def test_account_events_reconcile_cash_and_pnl_without_double_booking() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    result = reconcile_account_events(
        (
            AccountLedgerEvent(
                transition_id="fill-1-principal",
                observed_at=at,
                component="trade_principal",
                cash_delta=-1_000.0,
            ),
            AccountLedgerEvent(
                transition_id="fill-1-realized",
                observed_at=at,
                component="realized_pnl",
                pnl_delta=25.0,
            ),
            AccountLedgerEvent(
                transition_id="fill-1-fee",
                observed_at=at,
                component="fee",
                cash_delta=-2.0,
                pnl_delta=-2.0,
            ),
        )
    )

    assert result.cash_delta == -1_002.0
    assert result.pnl_delta == 23.0
    assert result.cash_component_totals == {
        "trade_principal": -1_000.0,
        "fee": -2.0,
    }
    assert result.pnl_component_totals == {"realized_pnl": 25.0, "fee": -2.0}
    assert result.evidence_hash == (
        "9167dbed28a4cbfe82ea92b86df1331bf0194394a214a012b5decde8da07c320"
    )


def test_equivalent_event_partition_has_same_totals_but_distinct_evidence() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    whole = reconcile_account_events(
        (AccountLedgerEvent("flow", at, "external_flow", cash_delta=10.0),)
    )
    split = reconcile_account_events(
        (
            AccountLedgerEvent("flow-a", at, "external_flow", cash_delta=4.0),
            AccountLedgerEvent("flow-b", at, "external_flow", cash_delta=6.0),
        )
    )

    assert whole.cash_delta == split.cash_delta == 10.0
    assert whole.cash_component_totals == split.cash_component_totals
    assert whole.evidence_hash != split.evidence_hash


def test_account_events_require_unique_ids_and_timestamp_order() -> None:
    at = datetime(2026, 7, 12, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="timestamp order"):
        reconcile_account_events(
            (
                AccountLedgerEvent("later", at + timedelta(seconds=1), "fee", -1.0),
                AccountLedgerEvent("earlier", at, "fee", -1.0),
            )
        )
    with pytest.raises(ValueError, match="unique transition_id"):
        reconcile_account_events(
            (
                AccountLedgerEvent("same", at, "fee", -1.0),
                AccountLedgerEvent("same", at, "fee", -1.0),
            )
        )


@pytest.mark.parametrize(
    "event",
    [
        AccountLedgerEvent("", datetime(2026, 7, 12, tzinfo=timezone.utc), "fee", -1.0),
        AccountLedgerEvent("x", datetime(2026, 7, 12), "fee", -1.0),
        AccountLedgerEvent("x", datetime(2026, 7, 12, tzinfo=timezone.utc), "", -1.0),
        AccountLedgerEvent("x", datetime(2026, 7, 12, tzinfo=timezone.utc), "mystery", -1.0),
        AccountLedgerEvent("x", datetime(2026, 7, 12, tzinfo=timezone.utc), "fee", float("nan")),
    ],
)
def test_account_events_fail_closed_on_invalid_contract(event: AccountLedgerEvent) -> None:
    with pytest.raises(ValueError, match="account ledger event"):
        reconcile_account_events((event,))


def test_interest_policy_change_applies_only_to_the_transition_using_it() -> None:
    snapshot = AccountInterestSnapshot(free_cash=1_000.0)
    first = calculate_interest_transition(
        snapshot,
        AccountInterestPolicy(periods_per_year=100.0, cash_credit_rate_annual=0.1),
    )
    second = calculate_interest_transition(
        snapshot,
        AccountInterestPolicy(periods_per_year=100.0, cash_credit_rate_annual=0.2),
    )
    assert first.cash_delta == pytest.approx(1.0)
    assert second.cash_delta == pytest.approx(2.0)




@pytest.mark.parametrize(
    "reason",
    ["market_unavailable", "unpriceable_position", "insolvent"],
)
def test_maintenance_terminal_facts_fail_closed_without_action(reason: str) -> None:
    decision = evaluate_maintenance(
        MaintenanceSnapshot(
            observed_at=12,
            equity=-1.0,
            requirement=10.0,
            terminal_reason=reason,  # type: ignore[arg-type]
        ),
        MaintenancePolicy(
            mode="propose_conservative",
            ordering_policy="relief_per_cost_desc",
        ),
    )
    assert decision.status == "unrestorable"
    assert decision.proposed_actions == ()
    assert reason in decision.reason_codes
    assert "no_restoring_action" in decision.reason_codes
