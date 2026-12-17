"""Broker-neutral order specification and order-sheet formatting.

This lives in the core package, not the live layer, because research needs to export
tomorrow's orders without installing or importing anything live. Previously the order
*format* was owned by `photontest_live`, so a research-side export would have had to either
import the live layer or define a second order format — and two definitions of an order
format is exactly the drift worth avoiding.

Nothing here touches broker connections, daemons, or live state. The extraction helpers take
plain dicts, which is what made the move possible at all.
"""

from photontest.orders.spec import (
    EXACT_MOC_CLOSE_COHORT,
    PROXY_CLOSE_MARKET_COHORT,
    OrderExport,
    OrderIntent,
    OrderPriceType,
    PendingOrderSpec,
    annotate_close_boundary_spec,
    extract_close_auction_orders,
    extract_tomorrow_open_orders,
    generate_intent_key,
)
from photontest.orders.sheet import (
    ORDER_SHEET_COLUMNS,
    ORDER_SHEET_SCHEMA_VERSION,
    build_tomorrows_order_sheet,
    load_order_artifact,
    order_export_from_payload,
    write_order_sheet,
)

__all__ = [
    "EXACT_MOC_CLOSE_COHORT",
    "ORDER_SHEET_COLUMNS",
    "ORDER_SHEET_SCHEMA_VERSION",
    "OrderExport",
    "OrderIntent",
    "OrderPriceType",
    "PendingOrderSpec",
    "annotate_close_boundary_spec",
    "build_tomorrows_order_sheet",
    "extract_close_auction_orders",
    "extract_tomorrow_open_orders",
    "generate_intent_key",
    "load_order_artifact",
    "order_export_from_payload",
    "write_order_sheet",
    "PROXY_CLOSE_MARKET_COHORT",
]
