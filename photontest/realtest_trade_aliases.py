from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

TradeAliasValueType = Literal[
    "float",
    "date_yyyymmdd_float",
    "numeric_side",
    "report_text",
]


@dataclass(frozen=True, slots=True)
class RealTestTradeAlias:
    id: str
    canonical_name: str
    aliases: tuple[str, ...]
    trade_record_key: str | None
    fallback_trade_record_keys: tuple[str, ...] = ()
    value_type: TradeAliasValueType = "float"
    default: float = np.nan
    public_formula: bool = True
    public_report_metadata: bool = False
    description: str = ""
    formula_aliases: tuple[str, ...] = ()

    def public_formula_aliases(self) -> tuple[str, ...]:
        if not self.public_formula:
            return ()
        if self.formula_aliases:
            return self.formula_aliases
        return (self.canonical_name,)


def _num(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    try:
        if pd.isna(value):
            return float(default)
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _side(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"long", "buy", "+1", "1"}:
            return 1.0
        if text in {"short", "sell", "-1"}:
            return -1.0
        if text in {"flat", "none", "0", ""}:
            return 0.0
    return _num(value, default)


def _date_yyyymmdd(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    try:
        if pd.isna(value):
            return float(default)
    except TypeError:
        pass
    if isinstance(value, (pd.Timestamp, datetime, date)):
        ts = pd.Timestamp(value)
        return float(ts.year * 10000 + ts.month * 100 + ts.day)
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    try:
        ts = pd.Timestamp(str(value))
    except (TypeError, ValueError):
        return float(default)
    if pd.isna(ts):
        return float(default)
    return float(ts.year * 10000 + ts.month * 100 + ts.day)


# 1d: data_ended (a held symbol without a bar for 5 sessions) is RealTest's end of data
REALTEST_EXIT_REASON_CODES = {"market": 1, "limit": 2, "stop": 3, "eod": 4, "end_of_data": 5, "data_ended": 5}
REALTEST_ENTRY_SKIP_REASON = 10
REALTEST_SKIP_REASON_CODES = dict(zip((
    "max_invested", "max_positions", "max_entries", "max_same_category", "max_same_symbol",
    "zero_quantity", "limit_not_hit", "stop_not_hit", "ambiguous_timing", "entry_skip",
    "max_setups", "max_exposure", "max_new_positions", "max_new_exposure", "max_new_invested",
    "stop_limit_not_hit", "no_data", "zero_volume", "setup_skip", "max_long_exposure",
    "max_long_invested", "max_net_exposure", "max_net_invested", "max_short_exposure",
    "max_short_invested", "min_free_cash", "min_net_exposure", "min_net_invested",
    "max_symbol_exposure", "max_symbol_invested", "max_category_exposure", "max_category_invested",
), range(1, 33)))


def latest_skip_reason_code(kind: str) -> int | None:
    """Numeric identity and latest-event timing are separate native contracts."""
    if kind in {"zero_quantity", "limit_not_hit"}:
        return None
    if kind == "entry_skip":
        return REALTEST_SKIP_REASON_CODES[kind]
    raise ValueError(f"T.Reason latest skip timing is native-unsettled for {kind!r}")


def exit_reason_code(kind: str) -> int:
    try:
        return REALTEST_EXIT_REASON_CODES[kind]
    except KeyError:
        raise ValueError(f"T.Reason has no native mapping for exit kind {kind!r}") from None


TRADE_ALIASES: tuple[RealTestTradeAlias, ...] = (
    RealTestTradeAlias("t_roll_costs", "T.RollCosts", ("T.RollCosts",), "roll_costs",
        default=0.0, formula_aliases=("T.RollCosts",),
        description="Allocated authored roll dollars; positive cost, negative rebate. Legacy supplied flows default to zero."),
    RealTestTradeAlias("t_reason", "T.Reason", ("T.Reason",), "reason_code", default=0.0),
    RealTestTradeAlias("t_value_in", "T.ValueIn", ("T.ValueIn",), "value_in", default=0.0),
    RealTestTradeAlias("t_value_out", "T.ValueOut", ("T.ValueOut",), "value_out", default=0.0),
    RealTestTradeAlias(
        "t_profit",
        "T.Profit",
        ("T.Profit", "t_profit", "tprofit", "last_trade_profit"),
        "pnl",
        default=0.0,
        formula_aliases=("T.Profit", "t_profit", "tprofit", "last_trade_profit"),
        description="Closed-trade profit.",
    ),
    RealTestTradeAlias(
        "t_net_pct",
        "T.NetPct",
        ("T.NetPct", "t_net_pct", "tnetpct"),
        "net_pct",
        ("pct_gain",),
        default=0.0,
        formula_aliases=("T.NetPct", "t_net_pct", "tnetpct"),
        description="Closed-trade net percent.",
    ),
    RealTestTradeAlias(
        "t_bars",
        "T.Bars",
        ("T.Bars", "t_bars", "tbars"),
        "bars",
        ("bars_held",),
        default=0.0,
        formula_aliases=("T.Bars", "t_bars", "tbars"),
        description="Closed-trade bars.",
    ),
    RealTestTradeAlias(
        "t_bars_held",
        "T.BarsHeld",
        ("T.BarsHeld", "t_bars_held", "tbarsheld", "last_trade_bars_held"),
        "bars_held",
        ("bars",),
        default=0.0,
        formula_aliases=("T.BarsHeld", "t_bars_held", "tbarsheld", "last_trade_bars_held"),
        description="Closed-trade bars held.",
    ),
    RealTestTradeAlias(
        "t_price_in",
        "T.PriceIn",
        ("T.PriceIn", "entry_price"),
        "entry_price",
        formula_aliases=("T.PriceIn",),
        description="Entry price.",
    ),
    RealTestTradeAlias(
        "t_price_out",
        "T.PriceOut",
        ("T.PriceOut", "exit_price"),
        "exit_price",
        formula_aliases=("T.PriceOut",),
        description="Exit price.",
    ),
    RealTestTradeAlias(
        "t_qty_in",
        "T.QtyIn",
        ("T.QtyIn", "qty_in"),
        "qty_in",
        ("shares",),
        default=0.0,
        formula_aliases=("T.QtyIn",),
        description="Entry quantity.",
    ),
    RealTestTradeAlias(
        "t_qty_out",
        "T.QtyOut",
        ("T.QtyOut", "qty_out"),
        "qty_out",
        ("shares",),
        default=0.0,
        formula_aliases=("T.QtyOut",),
        description="Exit quantity.",
    ),
    RealTestTradeAlias(
        "t_side",
        "T.Side",
        ("T.Side",),
        "side",
        value_type="numeric_side",
        default=0.0,
        formula_aliases=("T.Side",),
        description="Numeric trade side.",
    ),
    RealTestTradeAlias(
        "t_comm_in",
        "T.CommIn",
        ("T.CommIn", "entry_commission"),
        "entry_commission",
        default=0.0,
        formula_aliases=("T.CommIn",),
        description="Entry commission.",
    ),
    RealTestTradeAlias(
        "t_comm_out",
        "T.CommOut",
        ("T.CommOut", "exit_commission"),
        "exit_commission",
        ("commission",),
        default=0.0,
        formula_aliases=("T.CommOut",),
        description="Exit commission.",
    ),
    RealTestTradeAlias(
        "t_date_in",
        "T.DateIn",
        ("T.DateIn",),
        "entry_date",
        value_type="date_yyyymmdd_float",
        formula_aliases=("T.DateIn",),
        description="Entry date as YYYYMMDD float.",
    ),
    RealTestTradeAlias(
        "t_date_out",
        "T.DateOut",
        ("T.DateOut",),
        "exit_date",
        value_type="date_yyyymmdd_float",
        formula_aliases=("T.DateOut",),
        description="Exit date as YYYYMMDD float.",
    ),
    RealTestTradeAlias(
        "t_fraction",
        "T.Fraction",
        ("T.Fraction", "trade_fraction"),
        "fraction",
        default=0.0,
        formula_aliases=("T.Fraction",),
        description="Closed-trade fraction.",
    ),
    RealTestTradeAlias(
        "t_mae",
        "T.MAE",
        ("T.MAE", "trade_mae"),
        "mae",
        formula_aliases=("T.MAE",),
        description="Closed-trade MAE.",
    ),
    RealTestTradeAlias(
        "t_mfe",
        "T.MFE",
        ("T.MFE", "trade_mfe"),
        "mfe",
        formula_aliases=("T.MFE",),
        description="Closed-trade MFE.",
    ),
    RealTestTradeAlias(
        "t_symbol",
        "T.Symbol",
        ("T.Symbol",),
        "symbol",
        value_type="report_text",
        public_formula=False,
        public_report_metadata=True,
        description="Report-only trade symbol.",
    ),
    RealTestTradeAlias(
        "t_strategy",
        "T.Strategy",
        ("T.Strategy",),
        "strategy",
        value_type="report_text",
        public_formula=False,
        public_report_metadata=True,
        description="Report-only strategy name.",
    ),
)

FORMULA_TRADE_ALIASES = tuple(alias for alias in TRADE_ALIASES if alias.public_formula)
FORMULA_TRADE_ALIAS_NAMES = {alias.canonical_name for alias in FORMULA_TRADE_ALIASES}
REPORT_ONLY_TRADE_ALIAS_NAMES = {
    alias.canonical_name
    for alias in TRADE_ALIASES
    if alias.public_report_metadata and not alias.public_formula
}


def value_for_alias(alias: RealTestTradeAlias, trade_record: Mapping[str, Any],
                    row_dates: Any = None) -> float:
    """``row_dates``: the run's yyyymmdd date per grid row. An engine trade record keeps its entry / exit grid ROW
    (``entry_date`` / ``exit_date``, the causal key); with ``row_dates`` T.DateIn / T.DateOut read that row's date
    (RealTest guide 11744, 11748: numeric yyyymmdd), a row outside it the alias default."""
    keys = tuple(k for k in (alias.trade_record_key, *alias.fallback_trade_record_keys) if k)
    raw = None
    for key in keys:
        if key in trade_record:
            raw = trade_record[key]
            break
    if alias.value_type == "numeric_side":
        return _side(raw, alias.default)
    if alias.value_type == "date_yyyymmdd_float":
        if row_dates is not None and isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
            return float(row_dates[raw]) if 0 <= raw < len(row_dates) else float(alias.default)
        return _date_yyyymmdd(raw, alias.default)
    return _num(raw, alias.default)


__all__ = [
    "FORMULA_TRADE_ALIASES",
    "FORMULA_TRADE_ALIAS_NAMES",
    "REPORT_ONLY_TRADE_ALIAS_NAMES",
    "TRADE_ALIASES",
    "RealTestTradeAlias",
    "TradeAliasValueType",
    "value_for_alias",
]
