"""Canonical, immutable identity receipt for a completed research run.

The receipt records inputs and policies, not a second accounting model.  Financial
support labels are derived from PhotonTest's existing support matrix.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from typing import Any, Iterable


SCHEMA_VERSION = "photontest.run-receipt.v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def receipt_hash(receipt: dict[str, Any]) -> str:
    """Return the receipt hash, excluding its self-referential hash field."""
    return _hash({k: v for k, v in receipt.items() if k != "receipt_sha256"})


def _package_version() -> str:
    """The version of the code that runs, also from a source folder beside another installed one."""
    from photontest import __version__

    return __version__


def _first(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _financial_model(options: dict[str, Any], config: dict[str, Any], spec: Any) -> dict[str, Any]:
    # These values are copied from the validated run configuration. No defaults
    # are invented here: absence remains visible as null/empty in the receipt.
    # Engine fee rates are basis points; annual carrying rates are decimal fractions.
    fees = {
        key: options[key]
        for key in (
            "fee_model", "slippage_bps", "fee_bps", "commission_rate",
            "entry_fee_rate", "exit_fee_rate", "commission_fixed",
        )
        if key in options
    }
    slippage = {
        key: options[key]
        for key in ("slippage_bps", "slippage", "slippage_model", "volume_limit")
        if key in options
    }
    carrying = {
        key: options[key]
        for key in (
            "idle_cash", "account_interest_model", "cash_interest_rate_annual",
            "short_proceeds_interest_rate_annual", "margin_interest_rate_annual",
            "short_borrow_interest_rate_annual", "long_financing_rate_annual",
            "short_borrow_rate_annual", "financing_periods_per_year",
            "futures_roll_cost", "attribute_roll_per_trade",
        )
        if key in options
    }
    strategy_costs = []
    for row in config.get("strategies", []):
        if not isinstance(row, dict):
            continue
        costs = {
            key: row[key]
            for key in (
                "commission", "commission_fixed", "commission_rate",
                "entry_commission_rate", "exit_commission_rate",
            )
            if key in row
        }
        if costs:
            strategy_costs.append({"name": row.get("name"), **costs})
    if strategy_costs:
        fees["per_strategy"] = strategy_costs
    return {
        "account": {
            "initial_capital": getattr(spec, "initial_capital", config.get("initial_capital")),
            "shared_cash": _first(options, "shared_cash", default=True),
            "sizing_model": _first(options, "sizing_model", "qty_type"),
            "leverage": _first(options, "leverage", "max_leverage"),
            "margin_model": _first(options, "margin_model", "margin"),
        },
        "fees": fees,
        "slippage": slippage,
        "carrying_and_roll": carrying,
    }


def _support_matrix_identity() -> dict[str, Any]:
    try:
        from photontest.financial_realism_support import build_financial_realism_matrix

        matrix = build_financial_realism_matrix()
        return {
            "schema_version": matrix["schema_version"],
            "status": matrix["status"],
            "feature_status": {
                row["feature"]: row["level2_status"] for row in matrix["decisions"]
            },
        }
    except Exception as exc:  # receipt must expose unavailable identity, never hide it
        return {
            "schema_version": "unavailable",
            "status": "unavailable",
            "error": type(exc).__name__,
        }


def _timing_trace(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Expose lifecycle timing without inventing unavailable signal timestamps."""
    rows: list[dict[str, Any]] = []
    for trade in trades[:50]:
        rows.append({
            "strategy": trade.get("strategy"),
            "symbol": trade.get("symbol"),
            "signal": trade.get("signal_date", trade.get("setup_date")),
            "decision": trade.get("decision_date", trade.get("order_date")),
            "order": trade.get("order_date"),
            "fill": trade.get("entry_date"),
            "realization": trade.get("exit_date"),
        })
    available = {
        phase: sum(row.get(phase) is not None for row in rows)
        for phase in ("signal", "decision", "order", "fill", "realization")
    }
    return {
        "schema": "photontest.timing-trace.v1",
        "trade_count": len(trades),
        "sample_count": len(rows),
        "sample_limit": 50,
        "phase_value_counts": available,
        "status": "complete" if rows and all(value == len(rows) for value in available.values()) else "partial",
        "note": "Null phases are unavailable in the engine result and are not inferred.",
        "rows": rows,
    }
def build_run_receipt(
    run_id: str,
    portfolio_config: dict[str, Any],
    spec: Any,
    result: Any,
    *,
    warnings: Iterable[str] = (),
) -> dict[str, Any]:
    """Build the canonical completed-run receipt.

    The result hash covers the persisted economic outputs. A caller should store
    this object in the same atomic transaction that publishes those outputs.
    """
    config = dict(portfolio_config)
    options = dict(getattr(spec, "engine_options", None) or config.get("engine_options") or {})
    data = dict(getattr(spec, "data_provenance", None) or config.get("data_provenance") or {})
    # The worker binds these values after loading and returns them on ResultModel.
    # A parent-side spec may only contain requested/pre-run provenance, so never
    # let it masquerade as the executed identity when the result lacks one.
    executed_manifest = getattr(result, "input_manifest", None)
    executed_identity = getattr(result, "run_identity", None)
    if isinstance(executed_manifest, dict) and executed_manifest:
        input_manifest = dict(executed_manifest)
        data["input_manifest"] = input_manifest
        data.pop("run_identity", None)
        if isinstance(executed_identity, dict) and executed_identity:
            data["run_identity"] = dict(executed_identity)
        from photontest.app_services.services.run_preview import build_data_bound_preview

        data["execution_preview"] = build_data_bound_preview(input_manifest)
    else:
        input_manifest = None
        data.pop("input_manifest", None)
        data.pop("run_identity", None)
        data.pop("execution_preview", None)
    session = dict(config.get("session_policy") or options.get("session_policy") or {})
    source = _first(config, "source_text", "python_source")
    strategy_payload = source if source is not None else config.get("strategies", [])
    strategy_rows = config.get("strategies", [])
    python_rows = [
        row for row in strategy_rows
        if isinstance(row, dict) and str(row.get("strategy_type", "dsl")).lower() == "python"
    ]
    is_python = bool(python_rows) or str(config.get("strategy_type", "")).lower() == "python" or "python_source" in config
    python_contracts: list[dict[str, Any]] = []
    if python_rows:
        try:
            from photontest.python_strategy_registry import python_strategy_registry

            for row in python_rows:
                contract = python_strategy_registry.describe(str(row.get("python_strategy_id") or ""))
                python_contracts.append({
                    "strategy_id": contract["strategy_id"],
                    "strategy_version": contract["strategy_version"],
                    "content_sha256": contract["content_sha256"],
                    "parameters": dict(row.get("python_parameters") or {}),
                    "timing": {
                        "signal": contract["signal_timing"],
                        "decision": contract["decision_timing"],
                    },
                    "trust": contract["trust"],
                })
        except Exception as exc:
            python_contracts = [{"status": "unavailable", "error": type(exc).__name__}]

    result_payload = {
        "portfolio_metrics": getattr(result, "portfolio_metrics", {}),
        "metric_states": getattr(result, "metric_states", {}),
        "equity_dates": getattr(result, "equity_dates", []),
        "equity_curves": getattr(result, "equity_curves", {}),
        "trades": getattr(result, "trades", []),
    }
    # R9: the receipt is a FORMATTER over the core run input manifest, not a second schema.
    # When the worker result carries one (result.input_manifest), its identity-bearing
    # fields — timing semantics and the data-trust block — are read from it verbatim, so the
    # two artifacts cannot drift. The ad-hoc derivations below remain only as the fallback for
    # runs without a manifest.
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "software": {
            "photontest_version": _package_version(),
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": sys.platform,
        },
        "strategy": {
            "name": config.get("name"),
            "source_sha256": _hash(strategy_payload),
            "parameters": config.get("parameters", config.get("params", {})),
            "execution_boundary": "trusted_local_code" if is_python else "validated_dsl",
            "sandboxed": False,
            "python_contracts": python_contracts,
        },
        "data": data,
        "instrument_metadata": config.get("instrument_metadata", options.get("instrument_metadata")),
        "timing": (
            {
                "start_date": input_manifest.get("start_date"),
                "end_date": input_manifest.get("end_date"),
                "timezone": input_manifest.get("timezone"),
                "session": input_manifest.get("session"),
                "bar_completion": _first(session, "bar_completion", default=options.get("bar_completion")),
                "timeframe": input_manifest.get("timeframe"),
                "semantic_field_provenance": input_manifest.get("semantic_field_provenance"),
                "source": "input_manifest",
            }
            if input_manifest is not None
            else {
                "start_date": getattr(spec, "start_date", config.get("start_date")),
                "end_date": getattr(spec, "end_date", config.get("end_date")),
                "timezone": _first(session, "timezone", default=options.get("timezone")),
                "session": _first(session, "session", "name", default=options.get("session")),
                "bar_completion": _first(session, "bar_completion", default=options.get("bar_completion")),
                "timeframe": _first(session, "timeframe", default=config.get("timeframe")),
                "source": "receipt_fallback",
            }
        ),
        "data_trust": (
            input_manifest.get("data_trust")
            if input_manifest is not None and input_manifest.get("data_trust")
            else {
                "pit_status": "unvalidated",
                "findings": ["data_not_point_in_time"],
                "statement": "No run input manifest was available to this receipt.",
            }
        ),
        "timing_trace": _timing_trace(result_payload["trades"]),
        "financial_model": _financial_model(options, config, spec),
        "benchmark_and_annualization": {
            "benchmark": _first(config, "benchmark_source", default=options.get("benchmark_source")),
            "annualization": _first(options, "annualization", "periods_per_year"),
        },
        "engine": {
            "name": options.get("engine"),
            "options_sha256": _hash(options),
            "options": options,
        },
        "support_matrix": _support_matrix_identity(),
        "warnings": sorted({str(item) for item in warnings}),
        "result": {
            "identity_sha256": _hash(result_payload),
            "trade_count": len(result_payload["trades"]),
            "equity_point_count": len(result_payload["equity_dates"]),
            "metric_states": result_payload["metric_states"],
        },
    }
    # Adapter tests and third-party strategy objects may expose non-JSON scalar
    # wrappers. Persist their stable string form instead of letting a late DB
    # serialization failure turn an otherwise valid run into a false failure.
    # Temporal metadata is produced by ResultModel after the source/test/strategy
    # clocks have been resolved. Keep it verbatim in the receipt so presentation
    # can explain the executed timing contract without reconstructing it from
    # requested options. Older result objects do not carry this optional field.
    temporal_contract = getattr(result, "temporal_contract", None)
    if isinstance(temporal_contract, dict):
        receipt["temporal_contract"] = temporal_contract
    receipt = json.loads(_canonical(receipt).decode("utf-8"))
    receipt["receipt_sha256"] = receipt_hash(receipt)
    return receipt
