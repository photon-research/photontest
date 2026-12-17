"""Canonical account and temporal metadata for all result surfaces."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping, Sequence

from photontest.capital_sizing import resolve_capital_sizing
from photontest.offset_bars import validate_bar_offset


RESULT_SCHEMA_VERSION = "photontest.result.v3"
RESULT_MODEL_PERSISTED_PAYLOAD_VERSION = 3
MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION = 1
ACCOUNT_SUMMARY_SCHEMA_VERSION = "photontest.account-summary.v1"
TEMPORAL_RESULT_SCHEMA_VERSION = "photontest.temporal-result-contract.v1"
TARGET_RESULT_SCHEMA_VERSION = "photontest.target-result.v1"
LEARN_RESULT_SCHEMA_VERSION = "photontest.learn-result.v1"


def validate_sleeve_options(options: Mapping[str, Any]) -> tuple[list[int], list[float]]:
    """Consume portfolio-level offsets; child engine options remain scalar."""
    raw = options.get("bar_offset_minutes", 0)
    offsets = [validate_bar_offset(value) for value in raw] if isinstance(raw, list) else [validate_bar_offset(raw)]
    if not offsets or len(set(offsets)) != len(offsets):
        raise ValueError("bar_offset_minutes must contain distinct offsets and cannot be empty")
    weights = options.get("sleeve_weights")
    if weights is None:
        return offsets, [1.0 / len(offsets)] * len(offsets)
    if not isinstance(weights, (list, tuple)) or len(weights) != len(offsets):
        raise ValueError("sleeve_weights must have the same length as bar_offset_minutes")
    if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("sleeve_weights must be finite positive numbers")
    if not math.isclose(sum(weights), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("sleeve_weights must sum to 1")
    return offsets, [float(w) for w in weights]


def normalize_metric_values(
    metrics: Mapping[str, Any],
    *,
    trade_pnls: Sequence[Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Return finite JSON metric values plus explicit exceptional states."""
    values: dict[str, Any] = {}
    states: dict[str, dict[str, str]] = {}
    for raw_key, value in metrics.items():
        key = str(raw_key)
        if isinstance(value, Real) and not isinstance(value, bool):
            numeric = float(value)
            if math.isfinite(numeric):
                values[key] = value
                continue
            values[key] = None
            normalized_key = key.lower().replace("_", "").replace(" ", "")
            if numeric > 0.0 and normalized_key == "profitfactor":
                states[key] = {"status": "positive_infinity"}
            else:
                states[key] = {"status": "unavailable", "reason": "non_finite"}
            continue
        values[key] = value

    if trade_pnls is not None:
        profit_factor_key = next(
            (
                key
                for key in values
                if key.lower().replace("_", "").replace(" ", "") == "profitfactor"
            ),
            None,
        )
        if profit_factor_key is not None:
            finite_pnls = []
            for pnl in trade_pnls:
                try:
                    numeric_pnl = float(pnl)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(numeric_pnl):
                    finite_pnls.append(numeric_pnl)
            has_profit = any(pnl > 0.0 for pnl in finite_pnls)
            has_loss = any(pnl < 0.0 for pnl in finite_pnls)
            if not has_loss:
                values[profit_factor_key] = None
                states[profit_factor_key] = (
                    {"status": "positive_infinity"}
                    if has_profit
                    else {
                        "status": "unavailable",
                        "reason": "no_trades" if not trade_pnls else "no_loss_denominator",
                    }
                )
    return values, states


def build_account_summary(
    *,
    initial_equity: float,
    final_equity: float,
    free_cash: float,
    position_mark_value: float | None = None,
    curve_role: str,
    ledger_evidence_hash: str | None = None,
) -> dict[str, Any]:
    values = {
        "initial_equity": float(initial_equity),
        "final_equity": float(final_equity),
        "free_cash": float(free_cash),
    }
    for field, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
    if position_mark_value is None:
        position_mark = None
        residual = None
        closure_status = "not_verified"
    else:
        position_mark = float(position_mark_value)
        if not math.isfinite(position_mark):
            raise ValueError("position_mark_value must be finite")
        residual = values["free_cash"] + position_mark - values["final_equity"]
        if abs(residual) <= 1e-8:
            residual = 0.0
            closure_status = "closed"
        else:
            closure_status = "mismatched"
    return {
        "schema_version": ACCOUNT_SUMMARY_SCHEMA_VERSION,
        "curve_role": str(curve_role),
        **values,
        "position_mark_value": position_mark,
        "net_pnl": float(values["final_equity"] - values["initial_equity"]),
        "closure_residual": residual,
        "closure_status": closure_status,
        "ledger_evidence_hash": ledger_evidence_hash,
    }


def build_temporal_contract(
    *,
    timeframe: str,
    is_intraday: bool,
    bars_per_session: int,
    trading_days_per_year: int,
    bar_count: int,
    session_labels: Sequence[int] | None,
    session_policy: Mapping[str, Any] | None,
    bar_label: str = "close",
    signal_timing: str = "completed_bar",
    decision_timing: str = "completed_bar",
    order_timing: str = "next_bar",
    fill_timing: str = "next_bar_open",
    valuation_timing: str = "bar_close",
    realization_timing: str = "exit_fill",
    bar_offset_minutes: int | None = None,
    capital_factor: float | None = None,
    fixed_sizing_capital: float | None = None,
) -> dict[str, Any]:
    count = int(bar_count)
    labels = list(session_labels) if session_labels is not None else None
    policy = dict(session_policy) if session_policy is not None else None
    if bool(is_intraday):
        if labels is None or len(labels) != count:
            raise ValueError("intraday session_labels must align one-to-one with bars")
        if not policy:
            raise ValueError("intraday session_policy is required")
    contract = {
        "schema_version": TEMPORAL_RESULT_SCHEMA_VERSION,
        "timeframe": str(timeframe),
        "is_intraday": bool(is_intraday),
        "bars_per_session": int(bars_per_session),
        "trading_days_per_year": int(trading_days_per_year),
        "bar_label": str(bar_label),
        "bar_count": count,
        "session_label_count": len(labels) if labels is not None else 0,
        "session_policy": policy,
        "phases": {
            "signal": str(signal_timing),
            "decision": str(decision_timing),
            "order": str(order_timing),
            "fill": str(fill_timing),
            "valuation": str(valuation_timing),
            "economic_realization": str(realization_timing),
        },
    }
    if bar_offset_minutes is not None:
        offset = validate_bar_offset(bar_offset_minutes)
        if offset != 0:
            contract["bar_offset_minutes"] = offset
    factor, fixed = resolve_capital_sizing(
        {
            "capital_factor": 1.0 if capital_factor is None else capital_factor,
            "fixed_sizing_capital": fixed_sizing_capital,
        }
    )
    if factor != 1.0:
        contract["capital_factor"] = factor
    if fixed is not None:
        contract["fixed_sizing_capital"] = fixed
    return contract


__all__ = [
    "RESULT_SCHEMA_VERSION",
    "RESULT_MODEL_PERSISTED_PAYLOAD_VERSION",
    "MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION",
    "ACCOUNT_SUMMARY_SCHEMA_VERSION",
    "TEMPORAL_RESULT_SCHEMA_VERSION",
    "LEARN_RESULT_SCHEMA_VERSION",
    "normalize_metric_values",
    "build_account_summary",
    "build_temporal_contract",
    "validate_sleeve_options",
]
