"""
Declarative Strategy definition (fields and validation; Photon V3 compiles it)
"""
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from .order_timing import (
    normalize_entry_time,
    normalize_exit_order_time,
    normalize_exit_rule_time,
    normalize_order_tif,
)


@dataclass
class Strategy:
    """
    Declarative strategy definition similar to RealTest format
    
    Example:
        strategy = Strategy(
            name="mr_long",
            side="long", 
            entry_setup="C < 0.95 * min(O, C[1])",
            exit_rule="C > C[1] or bars_held >= 5",
            entry_limit="C * 0.98",
            exit_limit="fill_price * 1.02",
            parameters={'threshold': 0.95}
        )
    """
    name: str
    side: str  # 'long' or 'short'
    entry_setup: str
    exit_rule: str
    # Entry-only filter evaluated on the prior completed daily session.
    # Preparation/runtime binding is owned by the V3 engine path.
    daily_setup: Optional[str] = field(default=None, kw_only=True)
    entry_limit: Optional[str] = None
    exit_limit: Optional[str] = None
    entry_stop: Optional[str] = None
    exit_stop: Optional[str] = None
    entry_time: Optional[str] = None
    exit_time: Optional[str] = None
    exit_limit_time: Optional[str] = None
    exit_stop_time: Optional[str] = None
    # Per-strategy calendar clock: None (not set) runs on the data's timeframe; daily, weekly or monthly is that
    # clock (daily is stored as decision_timeframe "1d").
    bar_size: Optional[str] = None
    category: Optional[str] = None
    max_same_cat: Optional[int] = None
    # Per-strategy commission. `None` inherits the corresponding engine option; `0.0` is a
    # deliberate override to zero. Rates are bps of notional, `commission_fixed` is account
    # currency per fill, and all four are charged only under `fee_model="commission"`.
    # `commission` is a RealTest-compatible formula returning a signed account-currency
    # amount for one fill. Negative formula results are credits and are allowed.
    commission: Optional[str] = None
    futures_margin: Optional[str] = field(default=None, kw_only=True)
    roll_cost: Optional[str] = field(default=None, kw_only=True)
    commission_fixed: Optional[float] = None
    commission_rate: Optional[float] = None
    entry_commission_rate: Optional[float] = None
    exit_commission_rate: Optional[float] = None
    parameters: Optional[Dict[str, Any]] = None
    indicators: Optional[List[str]] = None
    vars: Optional[Dict[str, str]] = None
    selector: Optional[Dict[str, Any]] = None
    selector_ref: Optional[str] = None
    _selector_contract: Optional[Dict[str, Any]] = field(default=None, repr=False, compare=False)
    decision_timeframe: Optional[str] = field(default=None, kw_only=True)
    entry_order_tif: Optional[str] = field(default=None, kw_only=True)
    exit_limit_tif: Optional[str] = field(default=None, kw_only=True)
    exit_stop_tif: Optional[str] = field(default=None, kw_only=True)
    
    def __post_init__(self):
        """Initialize strategy after creation"""
        if self.parameters is None:
            self.parameters = {}
        if self.indicators is None:
            self.indicators = []
        
        # Validate side
        if self.side.lower() not in ['long', 'short']:
            raise ValueError("Side must be 'long' or 'short'")
        
        self.side = self.side.lower()
        self.entry_time = normalize_entry_time(self.entry_time, default=None)
        self.exit_time = normalize_exit_rule_time(self.exit_time, default=None)
        self.exit_limit_time = normalize_exit_order_time(
            self.exit_limit_time,
            default=None,
            field_name="exit_limit_time",
        )
        self.exit_stop_time = normalize_exit_order_time(
            self.exit_stop_time,
            default=None,
            field_name="exit_stop_time",
        )
        from .engine.strategy_clock import normalize_strategy_clock
        self.bar_size, self.decision_timeframe = normalize_strategy_clock(self.bar_size, self.decision_timeframe)
        self.entry_order_tif = normalize_order_tif(
            self.entry_order_tif, field_name="entry_order_tif"
        )
        self.exit_limit_tif = normalize_order_tif(
            self.exit_limit_tif, field_name="exit_limit_tif"
        )
        self.exit_stop_tif = normalize_order_tif(
            self.exit_stop_tif, field_name="exit_stop_tif"
        )
