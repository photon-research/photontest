"""
Enhanced Strategy class with position state variables, quantity types, and slippage modeling
"""
import numpy as np
from typing import Optional, Union
from dataclasses import dataclass, field
from .strategy import Strategy  # Import base Strategy class


@dataclass
class EnhancedStrategy(Strategy):
    """
    Enhanced strategy with position state variables, quantity types, and slippage
    
    New features over base Strategy:
    - Position state variables: bars_held, fill_price
    - Quantity types: percent, fraction, amount, money
    - Slippage modeling with expressions
    
    Example:
        strategy = EnhancedStrategy(
            name="enhanced_mr",
            side="long",
            entry_setup="C < 0.95 * C[1]",
            exit_rule="(C > fill_price * 1.02) | (bars_held >= 5)",
            qty_type="percent",
            quantity=0.2,
            slippage="0.0015 * fill_price + (0.001 * fill_price if is_exit else 0)"
        )
    """
    qty_type: str = "percent"  # percent, fraction, money, shares
    quantity: float = 0.95     # Quantity value (interpretation depends on qty_type)
    # Explicit RealTest compatibility mode.  None preserves Photon/Python's
    # established fill-price behavior; only authored OrderPrice opts in.
    qty_price: Optional[str] = field(default=None, kw_only=True)
    qty_round: Optional[Union[str, float]] = field(default=None, kw_only=True)
    price_round: Optional[Union[str, float]] = field(default=None, kw_only=True)
    allow_missing_bar: Optional[bool] = field(default=None, kw_only=True)
    allow_no_volume: Optional[bool] = field(default=None, kw_only=True)
    slippage: Optional[str] = None  # Slippage expression
    open_slip: Optional[str] = None
    close_slip: Optional[str] = None
    limit_slip: Optional[str] = None
    stop_slip: Optional[str] = None
    ignore_dividends: bool = False
    owner_fees_in_out: Optional[list] = None  # Dated signed FeesList amounts.
    owner_cash_in_out: Optional[list] = None  # Dated signed CashList deposits/withdrawals.
    
    def __post_init__(self):
        """Initialize enhanced strategy after creation"""
        super().__post_init__()  # Call parent initialization
        
        # Validate quantity type
        valid_qty_types = ['percent', 'fraction', 'money', 'shares']
        if str(getattr(self, "position_mode", "orders")).strip().lower() == "target":
            valid_qty_types.extend(['weight', 'value'])
        if self.qty_type not in valid_qty_types:
            raise ValueError(f"qty_type must be one of {valid_qty_types}")
        
        # Validate quantity value. Imported RealTest zero sizing is lowered to a
        # quantity expression before construction; the Python authoring surface
        # retains its established strictly-positive bound.
        if self.qty_type in ['percent', 'fraction', 'weight'] and not (0 < self.quantity <= 1):
            raise ValueError(f"For {self.qty_type}, quantity is a part of the account, above 0 and at most 1; it is "
                             f"{self.quantity:g} (Quantity: {self.quantity * 100:g} in a script). One position can be at "
                             "most the whole account, Quantity: 100 in a script")
        elif self.qty_type in ['money', 'value', 'shares'] and self.quantity <= 0:
            raise ValueError(f"For {self.qty_type}, quantity must be positive")

        if self.qty_price is not None:
            normalized_qty_price = str(self.qty_price).strip().lower().replace("-", "_")
            normalized_qty_price = {"orderprice": "order_price", "fillprice": "fill_price"}.get(
                normalized_qty_price, normalized_qty_price)
            if normalized_qty_price not in {"order_price", "fill_price"}:
                raise ValueError("qty_price must be 'order_price' or 'fill_price'")
            self.qty_price = normalized_qty_price

        for field_name in ("qty_round", "price_round"):
            value = getattr(self, field_name)
            if isinstance(value, (int, float, np.number)):
                numeric = float(value)
                if not np.isfinite(numeric) or numeric < 0.0:
                    raise ValueError(f"{field_name} must be finite and non-negative")
                setattr(self, field_name, numeric)

        for field_name in ("allow_missing_bar", "allow_no_volume"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be True, False, or None")
