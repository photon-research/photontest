"""
Order export format and utilities for live trading.

Defines the stable order export format for extracting "desired working orders"
from PhotonTest decision logic.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional
import hashlib
import json

PROXY_CLOSE_MARKET_COHORT = "equity_regular_session_proxy_close_market"
EXACT_MOC_CLOSE_COHORT = "equity_regular_session_exact_moc"
CLOSE_BOUNDARY_COHORT_METADATA_KEY = "close_boundary_cohort"
CLOSE_BOUNDARY_SEMANTICS_METADATA_KEY = "close_boundary_semantics"
CLOSE_BOUNDARY_REQUESTED_ORDER_TYPE_KEY = "requested_order_type"
CLOSE_BOUNDARY_SEMANTICS_PROXY_CLOSE_MARKET = "proxy_close_market"
CLOSE_BOUNDARY_SEMANTICS_EXACT_MOC = "exact_moc"

class OrderIntent(str, Enum):
    """Role of the order in the trading workflow."""
    ENTRY = "entry"
    EXIT_RULE = "exit_rule"       # Rule-based exit
    EXIT_STOP = "exit_stop"       # Stop loss
    EXIT_TARGET = "exit_target"   # Profit target

class OrderPriceType(str, Enum):
    """How the order should execute."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"

@dataclass
class PendingOrderSpec:
    """
    Broker-neutral specification of a pending order.
    
    This is the stable order export format - all live trading flows use this.
    """
    # Identity
    intent_key: str               # Stable identifier for this order's meaning
    symbol: str
    strategy_name: str
    # Order parameters
    side: str                     # "long" or "short" (PhotonTest convention)
    quantity: float
    price_type: OrderPriceType
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    # Intent and context
    intent: OrderIntent = OrderIntent.ENTRY
    execution_boundary: str = "open"  # "open" or "close"
    session_id: str = ""          # Target trading session (YYYY-MM-DD)
    # Linkage for bracket orders
    parent_intent_key: Optional[str] = None
    # Metadata
    setup_score: Optional[float] = None
    bars_held: int = 0            # For exit orders
    fill_price: Optional[float] = None  # Entry price for exit orders
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        from photontest.numeric_validation import require_finite_number, validate_order_numeric_metadata

        self.quantity = require_finite_number(self.quantity, "quantity", positive=True)
        if self.limit_price is not None:
            self.limit_price = require_finite_number(self.limit_price, "limit_price", positive=True)
        if self.stop_price is not None:
            self.stop_price = require_finite_number(self.stop_price, "stop_price", positive=True)
        if self.setup_score is not None:
            self.setup_score = require_finite_number(self.setup_score, "setup_score")
        if self.fill_price is not None:
            self.fill_price = require_finite_number(self.fill_price, "fill_price", positive=True)
        if isinstance(self.bars_held, bool) or not isinstance(self.bars_held, int) or self.bars_held < 0:
            raise ValueError("bars_held must be a nonnegative integer")
        validate_order_numeric_metadata(self.metadata)
    
    def to_dict(self) -> dict:
        return {
            "intent_key": self.intent_key,
            "symbol": self.symbol,
            "strategy_name": self.strategy_name,
            "side": self.side,
            "quantity": self.quantity,
            "price_type": self.price_type.value,
            "limit_price": self.limit_price,
            "stop_price": self.stop_price,
            "intent": self.intent.value,
            "execution_boundary": self.execution_boundary,
            "session_id": self.session_id,
            "parent_intent_key": self.parent_intent_key,
            "setup_score": self.setup_score,
            "bars_held": self.bars_held,
            "fill_price": self.fill_price,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> PendingOrderSpec:
        return cls(
            intent_key=d["intent_key"],
            symbol=d["symbol"],
            strategy_name=d["strategy_name"],
            side=d["side"],
            quantity=d["quantity"],
            price_type=OrderPriceType(d["price_type"]),
            limit_price=d.get("limit_price"),
            stop_price=d.get("stop_price"),
            intent=OrderIntent(d.get("intent", "entry")),
            execution_boundary=d.get("execution_boundary", "open"),
            session_id=d.get("session_id", ""),
            parent_intent_key=d.get("parent_intent_key"),
            setup_score=d.get("setup_score"),
            bars_held=d.get("bars_held", 0),
            fill_price=d.get("fill_price"),
            metadata=d.get("metadata", {}),
        )
    
    def to_broker_side(self) -> str:
        """Convert PhotonTest side to broker side (buy/sell)."""
        if self.intent == OrderIntent.ENTRY:
            return "buy" if self.side == "long" else "sell"
        else:  # Exit
            return "sell" if self.side == "long" else "buy"


def annotate_close_boundary_spec(
    spec: PendingOrderSpec,
    *,
    cohort_id: str,
    semantics: str,
    requested_order_type: str | None = None,
    extra_metadata: Optional[dict] = None,
) -> PendingOrderSpec:
    metadata = dict(spec.metadata or {}) if isinstance(spec.metadata, dict) else {}
    metadata[CLOSE_BOUNDARY_COHORT_METADATA_KEY] = str(cohort_id)
    metadata[CLOSE_BOUNDARY_SEMANTICS_METADATA_KEY] = str(semantics)
    if requested_order_type not in (None, ""):
        metadata[CLOSE_BOUNDARY_REQUESTED_ORDER_TYPE_KEY] = str(requested_order_type)
    if isinstance(extra_metadata, dict):
        metadata.update(extra_metadata)
    spec.metadata = metadata
    return spec

def generate_intent_key(
    deployment_id: str,
    strategy_name: str,
    symbol: str,
    intent: OrderIntent,
    execution_boundary: str,
    session_id: str,
    suffix: str = "",
    timeframe: str | None = None,
) -> str:
    """
    Generate a stable, deterministic intent_key for an order.
    
    The intent_key identifies "what this order means" - it should be stable
    across regeneration as long as the meaning is the same.
    """
    parts = [
        deployment_id,
        strategy_name,
        symbol,
        intent.value,
        execution_boundary,
        session_id,
    ]
    tf = str(timeframe or "").strip().lower()
    if tf and tf != "1d":
        parts.append(f"tf={tf}")
    if suffix:
        parts.append(suffix)
    raw = ":".join(parts)
    # Use a short hash for compactness but keep human-readable prefix
    h = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"{strategy_name}:{symbol}:{intent.value}:{h}"

@dataclass
class OrderExport:
    """
    Complete order export for a decision event.
    
    Contains all pending orders that should be working for the target session.
    """
    deployment_id: str
    session_id: str
    execution_boundary: str
    generated_at: datetime
    orders: list[PendingOrderSpec]
    # State used for generation
    equity_used: float = 0.0
    positions_snapshot: dict = field(default_factory=dict)
    # Metadata
    strategy_names: list[str] = field(default_factory=list)
    symbols_evaluated: list[str] = field(default_factory=list)
    generation_mode: str = "tomorrow_open"  # e.g. "legacy_shadow_tomorrow_open", "canonical_portfolio", or "close_auction"
    
    def to_dict(self) -> dict:
        return {
            "deployment_id": self.deployment_id,
            "session_id": self.session_id,
            "execution_boundary": self.execution_boundary,
            "generated_at": self.generated_at.isoformat(),
            "orders": [o.to_dict() for o in self.orders],
            "equity_used": self.equity_used,
            "positions_snapshot": self.positions_snapshot,
            "strategy_names": self.strategy_names,
            "symbols_evaluated": self.symbols_evaluated,
            "generation_mode": self.generation_mode,
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, d: dict) -> OrderExport:
        return cls(
            deployment_id=d["deployment_id"],
            session_id=d["session_id"],
            execution_boundary=d["execution_boundary"],
            generated_at=datetime.fromisoformat(d["generated_at"]),
            orders=[PendingOrderSpec.from_dict(o) for o in d["orders"]],
            equity_used=d.get("equity_used", 0.0),
            positions_snapshot=d.get("positions_snapshot", {}),
            strategy_names=d.get("strategy_names", []),
            symbols_evaluated=d.get("symbols_evaluated", []),
            generation_mode=d.get("generation_mode", "tomorrow_open"),
        )

def _entry_order_prices(
    symbol: str,
    price_type: OrderPriceType,
    entry_prices: dict[str, float],
) -> tuple[Optional[float], Optional[float]]:
    """(limit_price, stop_price) for an entry. One price per symbol cannot define a stop-limit."""
    if price_type == OrderPriceType.MARKET:
        return None, None
    price = entry_prices.get(symbol)
    if price_type == OrderPriceType.STOP_LIMIT or price is None:
        raise ValueError(f"{symbol}: a {price_type.value} entry needs its price(s); "
                         "entry_prices holds one price per symbol, so stop_limit is not supported here")
    return (price, None) if price_type == OrderPriceType.LIMIT else (None, price)


def extract_tomorrow_open_orders(
    deployment_id: str,
    strategy_name: str,
    symbols: list[str],
    session_id: str,
    # Strategy evaluation results
    entry_signals: dict[str, bool],      # symbol -> should enter
    entry_prices: dict[str, float],      # symbol -> limit/stop price
    entry_price_types: dict[str, OrderPriceType],
    entry_quantities: dict[str, float],
    setup_scores: dict[str, float],
    # Exit orders for existing positions
    exit_orders: list[dict],             # Pre-built exit order specs
    side: str = "long",
) -> list[PendingOrderSpec]:
    """
    Extract "tomorrow's orders" for the open of the next session.
    
    This is the RealTest-style "Tomorrow's Orders" workflow.
    """
    orders = []
    # Entry orders
    for symbol in symbols:
        if not entry_signals.get(symbol, False):
            continue
        qty = entry_quantities.get(symbol, 0)
        if qty <= 0:
            continue
        intent_key = generate_intent_key(
            deployment_id=deployment_id,
            strategy_name=strategy_name,
            symbol=symbol,
            intent=OrderIntent.ENTRY,
            execution_boundary="open",
            session_id=session_id,
        )
        price_type = entry_price_types.get(symbol, OrderPriceType.MARKET)
        limit_price, stop_price = _entry_order_prices(symbol, price_type, entry_prices)
        order = PendingOrderSpec(
            intent_key=intent_key,
            symbol=symbol,
            strategy_name=strategy_name,
            side=side,
            quantity=qty,
            price_type=price_type,
            limit_price=limit_price,
            stop_price=stop_price,
            intent=OrderIntent.ENTRY,
            execution_boundary="open",
            session_id=session_id,
            setup_score=setup_scores.get(symbol),
        )
        orders.append(order)
    # Exit orders
    for exit_spec in exit_orders:
        orders.append(PendingOrderSpec.from_dict(exit_spec))
    return orders

def extract_close_auction_orders(
    deployment_id: str,
    strategy_name: str,
    symbols: list[str],
    session_id: str,
    # Same structure as tomorrow_open
    entry_signals: dict[str, bool],
    entry_prices: dict[str, float],
    entry_price_types: dict[str, OrderPriceType],
    entry_quantities: dict[str, float],
    setup_scores: dict[str, float],
    exit_orders: list[dict],
    side: str = "long",
) -> list[PendingOrderSpec]:
    """
    Extract orders for the close auction of the current session.
    
    Uses MOC/LOC order types where supported.
    """
    orders = []
    for symbol in symbols:
        if not entry_signals.get(symbol, False):
            continue
        qty = entry_quantities.get(symbol, 0)
        if qty <= 0:
            continue
        intent_key = generate_intent_key(
            deployment_id=deployment_id,
            strategy_name=strategy_name,
            symbol=symbol,
            intent=OrderIntent.ENTRY,
            execution_boundary="close",
            session_id=session_id,
        )
        # For close auction, prefer MARKET (MOC) unless limit specified
        price_type = entry_price_types.get(symbol, OrderPriceType.MARKET)
        limit_price, stop_price = _entry_order_prices(symbol, price_type, entry_prices)
        order = PendingOrderSpec(
            intent_key=intent_key,
            symbol=symbol,
            strategy_name=strategy_name,
            side=side,
            quantity=qty,
            price_type=price_type,
            limit_price=limit_price,
            stop_price=stop_price,
            intent=OrderIntent.ENTRY,
            execution_boundary="close",
            session_id=session_id,
            setup_score=setup_scores.get(symbol),
        )
        orders.append(order)
    for exit_spec in exit_orders:
        spec = PendingOrderSpec.from_dict(exit_spec)
        spec.execution_boundary = "close"
        orders.append(spec)
    return orders

