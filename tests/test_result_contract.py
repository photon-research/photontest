from __future__ import annotations

import pytest

from photontest.result_contract import (
    build_account_summary,
    build_temporal_contract,
)


def test_account_summary_closes_cash_marks_and_equity() -> None:
    summary = build_account_summary(
        initial_equity=1000.0,
        final_equity=1125.0,
        free_cash=625.0,
        position_mark_value=500.0,
        curve_role="account",
        ledger_evidence_hash="a" * 64,
    )

    assert summary["net_pnl"] == 125.0
    assert summary["position_mark_value"] == 500.0
    assert summary["closure_residual"] == 0.0
    assert summary["ledger_evidence_hash"] == "a" * 64


def test_account_summary_exposes_independent_ledger_mismatch() -> None:
    summary = build_account_summary(
        initial_equity=1000.0,
        final_equity=1125.0,
        free_cash=625.0,
        position_mark_value=499.0,
        curve_role="account",
    )
    assert summary["closure_residual"] == -1.0
    assert summary["closure_status"] == "mismatched"


def test_account_summary_does_not_fabricate_closure_without_marks() -> None:
    summary = build_account_summary(
        initial_equity=1000.0, final_equity=1000.0, free_cash=1000.0,
        curve_role="account",
    )
    assert summary["closure_residual"] is None
    assert summary["closure_status"] == "not_verified"


@pytest.mark.parametrize("field", ["initial_equity", "final_equity", "free_cash"])
def test_account_summary_rejects_non_finite_values(field: str) -> None:
    values = {"initial_equity": 1000.0, "final_equity": 1001.0, "free_cash": 500.0}
    values[field] = float("nan")

    with pytest.raises(ValueError, match=field):
        build_account_summary(**values, curve_role="account")


def test_intraday_temporal_contract_requires_session_provenance() -> None:
    with pytest.raises(ValueError, match="session_labels"):
        build_temporal_contract(
            timeframe="5m",
            is_intraday=True,
            bars_per_session=78,
            trading_days_per_year=252,
            bar_count=2,
            session_labels=None,
            session_policy=None,
        )


def test_temporal_contract_records_all_economic_phases() -> None:
    contract = build_temporal_contract(
        timeframe="5m",
        is_intraday=True,
        bars_per_session=78,
        trading_days_per_year=252,
        bar_count=2,
        session_labels=[0, 0],
        session_policy={
            "kind": "economic_session",
            "market": "equity",
            "timezone": "America/New_York",
            "boundary_time": "09:30",
        },
        bar_label="start",
        signal_timing="completed_bar",
        decision_timing="completed_bar",
        order_timing="next_bar",
        fill_timing="next_bar_open",
        valuation_timing="bar_close",
        realization_timing="exit_fill",
    )

    assert contract["schema_version"] == "photontest.temporal-result-contract.v1"
    assert contract["session_label_count"] == 2
    assert contract["phases"] == {
        "signal": "completed_bar",
        "decision": "completed_bar",
        "order": "next_bar",
        "fill": "next_bar_open",
        "valuation": "bar_close",
        "economic_realization": "exit_fill",
    }
