"""R3: research-side next-session order list, as a separate derived artifact.

RealTest's ``OrdersFile`` is a backtest feature: after a run, write the broker-importable
order list for the next session. A completed Photon result deliberately publishes
``order_history`` empty — order state does not belong in the canonical result schema, where
it would put result byte-identity at risk for a derived artifact. So this module implements
the spec's other permitted input: a **reproducible re-evaluation of the final decision** from
strategies and data.

It reuses two existing pieces instead of rebuilding them:

- ``photontest.engine.orders_mode.emit_next_bar_orders`` — the backtest run plus one
  synthetic next bar, the same engine step a live engine-path deployment takes each cycle;
- the broker-neutral ``PendingOrderSpec``/``OrderExport`` types and the order-sheet formatter
  in ``photontest.orders``.

Scope, stated plainly: this is a **flat-book** export. The backtest runs from the strategies'
own data start, and at the last completed bar the engine's live seed input
(``engine.step_inputs``) replaces its book with the caller's: no positions, no target or
working-order planner state, and the account value ``equity``. Simulated holdings therefore
never become exit orders and simulated PnL never changes sizing. Open-position continuation
is refused rather than approximated. Sheet rows are the next bar's open market orders and
its resting stop/limit orders; fills decided on the synthetic close are not orders to send.
The target session is the engine's next-bar timestamp (weekday guess unless the data trade
every day or a calendar option is set); ``session_id`` supplies it explicitly, in the data's
timezone. Orders decided, priced or sized on the synthetic bar's data, and strategies whose
orders depend on an uncertain next period, are refused.

Provenance is a required machine-readable field (``generation_mode`` on the export and sheet,
plus a ``provenance`` key inside every order's metadata, which lands in the sheet's visible
``metadata_json`` CSV column) — this artifact can be imported straight into a broker, and a
label in a title row is not a control.

Non-goal: submitting orders.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

GENERATION_MODE = "research_next_session_reevaluation"

_PRICE_TYPES = {"market", "limit", "stop", "stop_limit"}
_EXIT_INTENTS = {"market": "exit_rule", "limit": "exit_target", "stop": "exit_stop", "stop_limit": "exit_stop"}


def _price(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def build_next_session_orders(
    strategies: list[Any],
    data: pd.DataFrame,
    *,
    equity: float,
    options: Mapping[str, Any] | None = None,
    positions: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    execution_boundary: str = "open",
    output: str | Path | None = None,
    output_format: str = "csv",
) -> dict[str, Any]:
    """Re-evaluate the final decision and return the next-session order sheet.

    Returns the sheet dict (schema ``photontest.order-sheet``, see ``photontest.orders``);
    writes it to ``output`` when given. The canonical backtest result is not touched.
    """
    from photontest.engine.orders_mode import emit_next_bar_orders
    from photontest.orders import OrderExport, build_tomorrows_order_sheet, write_order_sheet
    from photontest.orders.spec import OrderIntent, OrderPriceType, PendingOrderSpec

    if not isinstance(data.index, pd.MultiIndex):
        raise ValueError("data must be a (date, symbol) MultiIndex frame")
    if positions:
        raise ValueError(
            "next-session export currently supports a flat book only; carrying open "
            "positions needs the live deployment's engine session — export from the "
            "live deployment (photontest-live preview) instead"
        )
    if execution_boundary != "open":
        raise ValueError("next-session export lists next-bar open and resting orders only")
    last_bar = pd.Timestamp(data.index.get_level_values(0).max())
    next_timestamp = None
    if session_id is not None:
        next_timestamp = pd.Timestamp(session_id)
        if last_bar.tz is not None and next_timestamp.tz is None:
            next_timestamp = next_timestamp.tz_localize(last_bar.tz)
    run_options = dict(options or {})
    if "seed" in run_options:
        raise ValueError("next-session export sets the seed itself (the stated flat book)")
    run_options["seed"] = {"bar": last_bar, "positions": [], "account_value": float(equity),
                           "prior_targets": [], "working_orders": []}
    next_bar = emit_next_bar_orders(
        list(strategies), data, float(equity), run_options, next_timestamp=next_timestamp,
    )
    if next_bar.undetermined:
        raise ValueError(
            "next-session orders depend on an uncertain next period: "
            + "; ".join(f"{name}: {reason}" for name, reason in sorted(next_bar.undetermined.items()))
            + " (pass session_id or a calendar option)"
        )
    resolved_session = str(session_id or pd.Timestamp(next_bar.timestamp).strftime("%Y-%m-%d"))

    order_specs: list[PendingOrderSpec] = []
    for row in next_bar.orders.itertuples(index=False):
        if row.boundary not in {"open", "intraday"} or not float(row.quantity) > 0:
            continue
        if not bool(row.determined):
            raise ValueError(
                f"{row.strategy} {row.symbol} {row.action}: the order was decided, priced or sized "
                "on the synthetic next bar's data, so it is not an order to send"
            )
        order_type = str(row.order_type)
        if order_type not in _PRICE_TYPES:
            raise ValueError(f"unsupported next-bar order type {order_type!r} for {row.symbol}")
        intent = OrderIntent.ENTRY if row.action == "entry" else OrderIntent(_EXIT_INTENTS[order_type])
        order_specs.append(
            PendingOrderSpec(
                intent_key=str(row.order_key),
                symbol=str(row.symbol),
                strategy_name=str(row.strategy),
                side=str(row.side),
                quantity=float(row.quantity),
                price_type=OrderPriceType(order_type),
                limit_price=_price(row.limit_price),
                stop_price=_price(row.stop_price),
                intent=intent,
                execution_boundary="open",
                session_id=resolved_session,
                metadata={"provenance": GENERATION_MODE, "engine_boundary": str(row.boundary)},
            )
        )

    export = OrderExport(
        deployment_id="research",
        session_id=resolved_session,
        execution_boundary=execution_boundary,
        generated_at=datetime.now(timezone.utc),
        orders=order_specs,
        equity_used=float(equity),
        positions_snapshot={},
        generation_mode=GENERATION_MODE,
    )
    sheet = build_tomorrows_order_sheet(export, require_open_boundary=True)
    if output is not None:
        write_order_sheet(sheet, output=output, output_format=output_format)
    return sheet
