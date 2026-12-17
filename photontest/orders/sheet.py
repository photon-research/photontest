"""Operator-facing Tomorrow's Orders sheet export.

This module intentionally consumes existing broker-neutral order artifacts. It
does not evaluate strategies, contact brokers, or start the live daemon.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, TextIO

from photontest.orders.spec import (
    OrderExport,
    OrderPriceType,
    PendingOrderSpec,
)


ORDER_SHEET_COLUMNS = [
    "deployment_id",
    "session_id",
    "execution_boundary",
    "action",
    "broker_side",
    "symbol",
    "strategy_name",
    "intent",
    "side",
    "quantity",
    "signed_quantity",
    "order_type",
    "limit_price",
    "stop_price",
    "setup_score",
    "time_in_force",
    "intent_key",
    "parent_intent_key",
    "metadata_json",
    "generated_at",
]
ORDER_SHEET_SCHEMA_VERSION = "tomorrows_orders/v1"


def load_order_artifact(
    path: str | Path,
    *,
    deployment_id: str | None = None,
    session_id: str | None = None,
) -> OrderExport:
    """Load an OrderExport JSON object or a JSON list of PendingOrderSpec dicts."""
    payload = json.loads(Path(path).read_text())
    return order_export_from_payload(
        payload,
        deployment_id=deployment_id,
        session_id=session_id,
    )


def order_export_from_payload(
    payload: Any,
    *,
    deployment_id: str | None = None,
    session_id: str | None = None,
) -> OrderExport:
    if isinstance(payload, list):
        return _export_from_order_list(payload, deployment_id=deployment_id, session_id=session_id)
    if isinstance(payload, dict):
        if "orders" not in payload:
            raise ValueError("order artifact must contain an 'orders' list or be a list of order specs")
        if payload.get("deployment_id") and payload.get("generated_at"):
            export = OrderExport.from_dict(payload)
            if deployment_id:
                export.deployment_id = deployment_id
            if session_id:
                _apply_session_override(export, str(session_id))
            return export
        return _export_from_order_list(
            payload["orders"],
            deployment_id=deployment_id or str(payload.get("deployment_id") or ""),
            session_id=session_id or str(payload.get("session_id") or ""),
            positions_snapshot=payload.get("positions_snapshot") if isinstance(payload.get("positions_snapshot"), dict) else None,
        )
    raise ValueError("order artifact must be a JSON object or JSON list")


def build_tomorrows_order_sheet(
    export: OrderExport,
    *,
    require_open_boundary: bool = True,
) -> dict[str, Any]:
    """Convert an OrderExport into a deterministic operator order sheet."""
    if not export.deployment_id:
        raise ValueError("deployment_id is required for a Tomorrow's Orders sheet")
    default_session = str(export.session_id or "")
    if not default_session:
        raise ValueError("session_id is required for a Tomorrow's Orders sheet")

    rows: list[dict[str, Any]] = []
    seen_intent_keys: set[str] = set()
    generated_at = export.generated_at.isoformat()
    for order in sorted(export.orders, key=_order_sort_key):
        if order.intent_key in seen_intent_keys:
            raise ValueError(f"duplicate intent_key in order artifact: {order.intent_key}")
        seen_intent_keys.add(order.intent_key)
        session = str(order.session_id or default_session)
        if not session:
            raise ValueError(f"session_id is required for order {order.intent_key}")
        boundary = str(order.execution_boundary or export.execution_boundary or "open")
        if require_open_boundary and boundary != "open":
            raise ValueError(
                f"Tomorrow's Orders contains non-open execution boundary for {order.intent_key}: {boundary}"
            )
        _validate_order_prices(order)
        metadata = dict(order.metadata or {}) if isinstance(order.metadata, dict) else {}
        broker_side = order.to_broker_side()
        quantity = order.quantity
        signed_quantity = quantity if broker_side == "buy" else -quantity
        rows.append(
            {
                "deployment_id": export.deployment_id,
                "session_id": session,
                "execution_boundary": boundary,
                "action": broker_side.upper(),
                "broker_side": broker_side,
                "symbol": order.symbol,
                "strategy_name": order.strategy_name,
                "intent": order.intent.value,
                "side": order.side,
                "quantity": quantity,
                "signed_quantity": signed_quantity,
                "order_type": _display_order_type(order, metadata),
                "limit_price": order.limit_price,
                "stop_price": order.stop_price,
                "setup_score": order.setup_score,
                "time_in_force": str(metadata.get("time_in_force") or ""),
                "intent_key": order.intent_key,
                "parent_intent_key": order.parent_intent_key or "",
                "metadata_json": json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                "generated_at": generated_at,
            }
        )
    return {
        "schema_version": ORDER_SHEET_SCHEMA_VERSION,
        "columns": list(ORDER_SHEET_COLUMNS),
        "deployment_id": export.deployment_id,
        "session_id": default_session,
        "execution_boundary": str(export.execution_boundary or "open"),
        "generated_at": generated_at,
        "generation_mode": export.generation_mode,
        "equity_used": export.equity_used,
        "positions_snapshot": export.positions_snapshot,
        "strategy_names": export.strategy_names,
        "symbols_evaluated": export.symbols_evaluated,
        "row_count": len(rows),
        "orders": rows,
    }


def write_order_sheet(
    sheet: dict[str, Any],
    *,
    output: str | Path | None = None,
    output_format: str = "csv",
) -> None:
    """Write a sheet to stdout or a file as CSV/JSON."""
    fmt = str(output_format or "csv").lower()
    if fmt not in {"csv", "json"}:
        raise ValueError("output_format must be 'csv' or 'json'")
    if output:
        with Path(output).open("w", newline="") as f:
            _write_sheet_to_file(sheet, f, output_format=fmt)
        return
    _write_sheet_to_file(sheet, sys.stdout, output_format=fmt)


def _write_sheet_to_file(sheet: dict[str, Any], f: TextIO, *, output_format: str) -> None:
    if output_format == "json":
        json.dump(sheet, f, indent=2)
        f.write("\n")
        return
    writer = csv.DictWriter(f, fieldnames=ORDER_SHEET_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in sheet.get("orders", []):
        writer.writerow({k: _csv_cell(row.get(k)) for k in ORDER_SHEET_COLUMNS})


def _export_from_order_list(
    raw_orders: Iterable[Any],
    *,
    deployment_id: str | None,
    session_id: str | None,
    positions_snapshot: dict | None = None,
) -> OrderExport:
    specs = [PendingOrderSpec.from_dict(order) for order in raw_orders]
    resolved_session = str(session_id or _single_nonempty([spec.session_id for spec in specs]) or "")
    if not deployment_id:
        raise ValueError("deployment_id is required when input is a pending-order list")
    if not resolved_session:
        raise ValueError("session_id is required when input is a pending-order list")
    if session_id:
        for spec in specs:
            spec.session_id = resolved_session
    return OrderExport(
        deployment_id=str(deployment_id),
        session_id=resolved_session,
        execution_boundary=_single_nonempty([spec.execution_boundary for spec in specs]) or "open",
        generated_at=datetime.now(timezone.utc),
        orders=specs,
        positions_snapshot=dict(positions_snapshot or {}),
        strategy_names=sorted({spec.strategy_name for spec in specs if spec.strategy_name}),
        symbols_evaluated=sorted({spec.symbol for spec in specs if spec.symbol}),
        generation_mode="tomorrow_open_order_sheet",
    )


def _single_nonempty(values: Iterable[str]) -> str:
    vals = sorted({str(v) for v in values if str(v or "").strip()})
    if len(vals) > 1:
        raise ValueError(f"order artifact contains mixed values where one value is required: {vals}")
    return vals[0] if vals else ""


def _apply_session_override(export: OrderExport, session_id: str) -> None:
    export.session_id = session_id
    for order in export.orders:
        order.session_id = session_id


def _order_sort_key(order: PendingOrderSpec) -> tuple[str, str, str, str, str]:
    return (
        str(order.session_id or ""),
        str(order.symbol or ""),
        str(order.strategy_name or ""),
        str(order.intent.value),
        str(order.intent_key or ""),
    )


def _validate_order_prices(order: PendingOrderSpec) -> None:
    if float(order.quantity or 0) <= 0:
        raise ValueError(f"quantity must be positive for order {order.intent_key}")
    if order.price_type == OrderPriceType.LIMIT and order.limit_price is None:
        raise ValueError(f"limit_price is required for limit order {order.intent_key}")
    if order.price_type == OrderPriceType.STOP and order.stop_price is None:
        raise ValueError(f"stop_price is required for stop order {order.intent_key}")
    if order.price_type == OrderPriceType.STOP_LIMIT:
        if order.limit_price is None or order.stop_price is None:
            raise ValueError(f"limit_price and stop_price are required for stop_limit order {order.intent_key}")


def _display_order_type(order: PendingOrderSpec, metadata: dict[str, Any]) -> str:
    metadata_order_type = str(metadata.get("order_type") or "").strip()
    if metadata_order_type:
        return metadata_order_type
    return order.price_type.value


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    # Order-spec validation coerces every quantity to float, so a 5-share order arrives
    # here as 5.0 and printed as "5.0" / "-5.0" in the sheet a human executes from.
    # Integral floats render as integers; fractional quantities (crypto) are untouched.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value
