"""Financial-realism support decisions for the bounded production subset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


FINANCIAL_REALISM_SCHEMA = "photontest.financial-realism.support-matrix.v1"

REQUIRED_FINANCIAL_FEATURES = (
    "shared_cash",
    "non_shared_cash",
    "short_proceeds",
    "cash_interest",
    "borrow_and_fees",
    "margin",
    "leverage",
    "futures_tick_value_margin",
    "fx_conversion",
    "volume_caps_spill_partial_fills",
    "roll_costs",
    "lot_level_accounting",
    "orders_account_state",
)


@dataclass(frozen=True)
class FinancialRealismDecision:
    feature: str
    level2_status: str
    support_scope: str
    exclusions: str
    evidence_tests: tuple[str, ...]
    fail_closed_behavior: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "level2_status": self.level2_status,
            "support_scope": self.support_scope,
            "exclusions": self.exclusions,
            "evidence_tests": list(self.evidence_tests),
            "fail_closed_behavior": self.fail_closed_behavior,
            "notes": self.notes,
        }


def default_financial_realism_decisions() -> tuple[FinancialRealismDecision, ...]:
    return (
        FinancialRealismDecision(
            feature="shared_cash",
            level2_status="supported",
            support_scope="Shared-cash Photon accounting for percent/share sizing, positions, realized/unrealized PnL, deterministic costs, and public RealTest-spine corpus fixtures.",
            exclusions="Not a native RealTest internal ledger parity claim.",
            evidence_tests=(
                "tests/test_accounting_identity.py",
                "tests/test_engine_realism_accounting_identity.py",
                "tests/test_engine_sizing_cash_photon.py",
                "tests/test_realtest_production_subset_probes.py",
                "tests/test_production_corpus.py",
            ),
            fail_closed_behavior="Default-on accounting audit raises on inconsistent cash/marks/equity terms.",
        ),
        FinancialRealismDecision(
            feature="non_shared_cash",
            level2_status="partial",
            support_scope="Per-strategy cash bucket sizing and selected non-shared cash behavior are tested.",
            exclusions="Independent side-2 accounting audit under non-shared cash is degraded and warned; non-shared leverage is not a Level 2 claim.",
            evidence_tests=(
                "tests/test_engine_sizing_cash_photon.py",
                "tests/test_engine_realism_accounting_identity.py",
            ),
            fail_closed_behavior="Known degraded accounting audit emits an explicit warning instead of pretending independent proof exists.",
        ),
        FinancialRealismDecision(
            feature="short_proceeds",
            level2_status="partial",
            support_scope="`balances_v1` segregates open-short entry proceeds from free cash and posts calendar-date short-proceeds credit on entry price, remaining shares and point value. Native RealTest named rates select this model automatically; explicit Photon options may select it directly.",
            exclusions="Imported parity is bounded to shared, no-StartPercent, compounded account strategies; partial-quantity/aggregate-average-price cases remain refused. Broker proceeds availability is outside Level 2.",
            evidence_tests=(
                "tests/test_engine_rt_margin_naming_photon.py",
                "tests/test_engine_account_interest_model.py",
            ),
            fail_closed_behavior="Nonzero balance rates require dated bars; invalid model/rate configuration fails closed under strict validation.",
        ),
        FinancialRealismDecision(
            feature="cash_interest",
            level2_status="partial",
            support_scope="`balances_v1` posts cash credit once at the first bar of a new date from prior-close positive free cash, using calendar days divided by 365.25, and records component-ledger evidence. Native RealTest named rates select this model automatically; explicit Photon options may select it directly.",
            exclusions="Imported parity is bounded to shared, no-StartPercent, compounded account strategies. Broker statement parity and full RealTest account-model parity are not claimed.",
            evidence_tests=(
                "tests/test_engine_rt_margin_naming_photon.py",
                "tests/test_engine_account_interest_model.py",
                "tests/test_account_ledger.py",
            ),
            fail_closed_behavior="Absent/off models preserve normalized default identity; unknown models and invalid pure policies fail closed.",
        ),
        FinancialRealismDecision(
            feature="borrow_and_fees",
            level2_status="supported",
            support_scope="Deterministic fee/slippage and the separate snake-case per-position short-borrow model on held notional; balance-model short-loan interest uses entry-price basis and calendar-date posting.",
            exclusions="Broker borrow availability/locate workflow is live/broker scope, not Level 2 backtest accounting. Imported partial-quantity/aggregate-average-price cases remain refused.",
            evidence_tests=(
                "tests/test_engine_slippage_fees_photon.py",
                "tests/test_engine_margin_interest_photon.py",
                "tests/test_engine_rt_margin_naming_photon.py",
                "tests/test_driver_event_realism.py",
                "tests/test_engine_event_realism_photon.py",
            ),
            fail_closed_behavior="Strict runtime option errors raise; non-strict invalid options surface structured warnings.",
        ),
        FinancialRealismDecision(
            feature="margin",
            level2_status="partial",
            support_scope="Debit-side RealTest naming, the separate per-position notional-financing model, calendar-date borrowed-cash balance interest, optional canonical account-event evidence across every engine cash mutation, futures maintenance warnings/proposals, and explicit next-bar engine liquidation scheduling through normal exits.",
            exclusions="Broker/exchange liquidation certification and externally persisted simulator process-resume remain unsupported and are not a Level 2 claim.",
            evidence_tests=(
                "tests/test_engine_margin_interest_photon.py",
                "tests/test_engine_rt_margin_naming_photon.py",
                "tests/test_engine_account_interest_model.py",
                "tests/test_engine_futures_margin_photon.py",
            ),
            fail_closed_behavior="Maintenance breach emits a structured warning; explicit scheduling cancels/gates new exposure and has bounded attempts plus terminal evidence.",
        ),
        FinancialRealismDecision(
            feature="leverage",
            level2_status="partial",
            support_scope="Bounded leverage options exist for shared-cash tested paths.",
            exclusions="Non-shared-cash leverage and broker margin semantics are excluded from Level 2.",
            evidence_tests=(
                "tests/test_leverage_model.py",
                "tests/test_engine_realism_accounting_identity.py",
            ),
            fail_closed_behavior="Invalid runtime options surface warnings or raise under strict exceptions.",
        ),
        FinancialRealismDecision(
            feature="futures_tick_value_margin",
            level2_status="partial",
            support_scope="PointValue, TickSize aliasing, and FuturesMargin warning path are tested.",
            exclusions="Broker/exchange margin liquidation and live futures roll/position management are Level 3/live scope.",
            evidence_tests=(
                "tests/test_engine_tick_rollcost_naming_photon.py",
                "tests/test_engine_futures_margin_photon.py",
                "tests/test_engine_realism_accounting_identity.py",
                "tests/test_futures_trade_contract_annotations.py",
            ),
            fail_closed_behavior="Bad/unsupported futures realism assumptions remain warnings or excluded features, not silent parity claims.",
        ),
        FinancialRealismDecision(
            feature="fx_conversion",
            level2_status="excluded",
            support_scope="Single-currency USD-style Level 2 accounting only.",
            exclusions="FX conversion and multicurrency cash accounting are outside the Level 2 production subset.",
            evidence_tests=(
                "tests/test_cost_realism_deltas_docs.py",
            ),
            fail_closed_behavior="Docs and support matrix exclude FX rather than silently assuming conversion.",
        ),
        FinancialRealismDecision(
            feature="volume_caps_spill_partial_fills",
            level2_status="partial",
            support_scope="Bounded volume participation, overflow/remainder, and event-realism cost inputs are tested.",
            exclusions="Intraday venue-level fill realism, full broker partial-fill lifecycle, and live volume integration are outside Level 2.",
            evidence_tests=(
                "tests/test_engine_event_realism_photon.py",
                "tests/test_driver_event_realism.py",
                "tests/test_engine_slippage_model_photon.py",
            ),
            fail_closed_behavior="Required event-realism inputs fail closed when configured as required and absent.",
        ),
        FinancialRealismDecision(
            feature="roll_costs",
            level2_status="partial",
            support_scope="Legacy matrix-supplied roll gaps plus portable observed contract transitions and explicit synthetic notional-bps costs are tested through the PC1 ledger.",
            exclusions="No price-jump inference, contract-level close/open fill simulation, multicurrency roll accounting, or automatic live held-position roll is claimed by this feature.",
            evidence_tests=(
                "tests/test_engine_futures_roll.py",
                "tests/test_engine_tick_rollcost_naming_photon.py",
                "tests/test_engine_realism_accounting_identity.py",
                "tests/test_futures_identity.py",
                "tests/test_futures_roll_cost_preparation.py",
                "tests/test_futures_trade_contract_annotations.py",
            ),
            fail_closed_behavior="Ambiguous identity/cost inputs fail before execution; legacy bad matrices remain warned/disabled without corrupting equity.",
        ),
        FinancialRealismDecision(
            feature="lot_level_accounting",
            level2_status="excluded",
            support_scope="Aggregate trade/position accounting only for Level 2.",
            exclusions="Tax-lot or broker-lot accounting is not a Level 2 claim.",
            evidence_tests=(
                "tests/test_accounting_identity.py",
                "tests/test_financial_realism_support_matrix.py",
            ),
            fail_closed_behavior="Lot-specific claims are excluded from the release subset rather than inferred from aggregate PnL.",
        ),
        FinancialRealismDecision(
            feature="orders_account_state",
            level2_status="partial",
            support_scope="Backtest order/account-state materialization only where public order tests cover the behavior.",
            exclusions="Broker account-state reconciliation is Level 3/live scope.",
            evidence_tests=(
                # The V0-era order tests retired with the legacy engines (2026-07-30); the
                # photon working-order suites are the evidence for this row.
                "tests/test_engine_working_orders_photon.py",
                "tests/test_engine_working_orders_mode_photon.py",
            ),
            fail_closed_behavior="Unsupported account/order surfaces remain outside Level 2 until a contract test promotes them.",
        ),
    )


def build_financial_realism_matrix(
    decisions: tuple[FinancialRealismDecision, ...] | None = None,
) -> dict[str, Any]:
    rows = decisions if decisions is not None else default_financial_realism_decisions()
    features = [row.feature for row in rows]
    duplicate_features = sorted(
        feature for feature in set(features) if features.count(feature) > 1
    )
    missing_features = sorted(set(REQUIRED_FINANCIAL_FEATURES) - set(features))
    unknown_features = sorted(set(features) - set(REQUIRED_FINANCIAL_FEATURES))
    unresolved = [
        row.feature
        for row in rows
        if row.level2_status not in {"supported", "partial", "excluded"}
    ]
    return {
        "schema_version": FINANCIAL_REALISM_SCHEMA,
        "feature_count": len(rows),
        "missing_features": missing_features,
        "unknown_features": unknown_features,
        "duplicate_features": duplicate_features,
        "unresolved_features": unresolved,
        "status": "complete" if not (missing_features or unknown_features or duplicate_features or unresolved) else "invalid",
        "decisions": [row.to_dict() for row in rows],
    }


def existing_evidence_paths(root: str | Path) -> dict[str, list[str]]:
    base = Path(root)
    out: dict[str, list[str]] = {}
    for row in default_financial_realism_decisions():
        out[row.feature] = [
            path for path in row.evidence_tests if (base / path).exists()
        ]
    return out
