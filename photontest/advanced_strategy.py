"""Advanced strategy model for Photon order-state features.

This dataclass is the main authoring surface for advanced entry/exit order
expressions used by Photon, advanced_fast, and import/export adapters.

Important gotchas:
- Order expressions stay as raw DSL strings here; compile-time timing and fill
    semantics are handled later by the engine compiler and driver.
- `entry_limit` and `entry_stop` may both be present, but stop-limit behavior is
    still an engine-level specialized path.
- `entry_time` is a per-strategy scalar timing control for market and stop/limit
    entries.
- `exit_time`, `exit_limit_time`, and `exit_stop_time` are per-family scalar
    timing controls. They do not shift expression strings here; the Photon
    runtime separates formula-bar context from runtime exit-state context.
- `limit_extra` controls intraday limit-touch inference only; it never changes
    the stored limit price itself.
"""
from typing import Any, Mapping, Optional
from dataclasses import dataclass, field
import dataclasses
from .strategy_base import StrategyBase

from .dsl_field_contract import TARGET_EVENT_FIELDS, rewrite_target_events, target_event_formulas  # noqa: F401


def target_events_error(events: Any, *, position_mode: Any = "target", quantity_expr: Any = None,
                        entry_time: Any = None, exit_time: Any = None) -> Optional[str]:
    """Why a `target_events` mapping is invalid on this strategy, or None (one rule for every surface)."""
    if events is None:
        return None
    if str(position_mode or "orders").strip().lower() != "target":
        return "target_events needs position_mode='target'"
    if not isinstance(events, Mapping):
        return "target_events must be a mapping of event to target formula"
    keys = set(events)
    if len(keys) == 1 and keys <= set(TARGET_EVENT_FIELDS):
        return ("target_events needs both next_open and this_close; for one event use quantity_expr with "
                f"entry_time={next(iter(keys))!r}")
    if keys != set(TARGET_EVENT_FIELDS):
        return f"target_events keys must be exactly next_open and this_close, got {sorted(map(str, keys))}"
    for event, formula in events.items():
        if not isinstance(formula, str) or not formula.strip():
            return f"target_events[{event!r}] must be a non-empty formula"
    for name, value in (("quantity_expr", quantity_expr), ("entry_time", entry_time), ("exit_time", exit_time)):
        if value is not None and str(value).strip():
            return f"target_events replaces {name}: leave {name} unset"
    return None


@dataclass
class AdvancedStrategy(StrategyBase):
    """
    Advanced strategy with sophisticated order types
    
    Extends StrategyBase with:
    - EntryLimit: Limit orders for entries
    - EntryStop: Stop orders for entries (breakouts)
    - ExitLimit: Profit target limit orders
    - ExitStop: Stop loss orders
    
    Example:
        strategy = AdvancedStrategy(
            name="advanced_momentum",
            side="long",
            entry_setup="C > ma_20 & rsi_14 > 50",
            entry_limit="C - 0.5 * atr_14",              # Buy below current price
            exit_rule="C < ma_20",                        # Trend following exit
            exit_limit="fill_price * 1.08",               # 8% profit target
            exit_stop="fill_price * 0.92",                # 8% stop loss
            max_positions=5,
            qty_type="percent",
            quantity=0.18
        )
    """
    entry_limit: Optional[str] = None      # Entry limit order expression
    entry_stop: Optional[str] = None       # Entry stop order expression  
    exit_limit: Optional[str] = None       # Exit limit order expression (profit target)
    exit_stop: Optional[str] = None        # Exit stop order expression (stop loss)
    limit_extra: Optional[str] = None      # Extra excursion required for intraday limit fills
    # Optional dynamic quantity expression (RealTest-style quantity_multiplier formulas)
    quantity_expr: Optional[str] = None
    # Partial-exit quantities are fractions of the current position (0..1).
    exit_qty: Optional[str] = None
    exit_limit_qty: Optional[str] = None
    exit_stop_qty: Optional[str] = None
    # Post-allocation ordering and final absolute-share adjustment.
    entry_score: Optional[str] = None
    qty_final: Optional[str] = None
    # Event-timed targets (target mode, Rust core, backtests): {"next_open": formula, "this_close": formula}; the
    # owner trades to each event's target at that event (docs/reference/TARGET_POSITION_MODE.md).
    target_events: Optional[dict] = field(default=None, kw_only=True, metadata={"digest_omit_none": True})

    def __post_init__(self):
        """Initialize advanced strategy after creation"""
        super().__post_init__()  # Call parent initialization
        if self.target_events is not None:
            self.target_events = dict(self.target_events)
        error = target_events_error(self.target_events, position_mode=self.position_mode,
                                    quantity_expr=self.quantity_expr, entry_time=self.entry_time,
                                    exit_time=self.exit_time)
        if error:
            raise ValueError(f"strategy {self.name!r}: {error}")
        # Note: entry_limit + entry_stop can both be provided.
        # The execution engine applies a deterministic priority when both are present.

    @classmethod
    def from_base(cls, base: "AdvancedStrategy", **overrides: Any) -> "AdvancedStrategy":
        """
        Create a new AdvancedStrategy by copying all fields from ``base`` and
        applying any explicit overrides.

        This is the preferred way to define a strategy "based on" another
        without repeating all configuration fields.
        """
        base_kwargs = {
            field.name: getattr(base, field.name)
            for field in dataclasses.fields(base)
        }
        # Never propagate any internal/meta attributes here if added in future
        base_kwargs.update(overrides)
        return cls(**base_kwargs)

    def apply_using(self, base: "AdvancedStrategy") -> None:
        """
        Apply missing fields from ``base`` to this strategy instance.

        Only fields that are currently unset/empty (None or empty list/dict/str)
        are copied. Any explicitly set attributes on ``self`` are preserved.
        This is useful for post-hoc inheritance:

            s2.apply_using(s1)
            s2.entry_setup = "..."
        """
        for field in dataclasses.fields(self):
            name = field.name
            if name.startswith("_"):
                # Skip any potential internal fields
                continue
            current = getattr(self, name)
            base_val = getattr(base, name, None)
            if current is None:
                setattr(self, name, base_val)
            elif isinstance(current, (list, dict, str)) and not current:
                setattr(self, name, base_val)
