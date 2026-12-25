"""Pure fill-price math for the Photon engine driver (WS5.2 driver split).

Stateless, side-effect-free helpers lifted verbatim from `driver.py` so the
share-sizing and cost-bps identities live in one focused, testable module.
No engine state — matches the dependency-injection pattern of
`driver_entry_semantics.py`.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP, localcontext

import numpy as np


# QtyType spellings the engine sizes, by canonical mode. Live order sizing uses the
# same table, so one spelling cannot size differently in the backtest and live.
QTY_TYPE_MODES = {
    "shares": "shares",
    "share": "shares",
    "units": "shares",
    "unit": "shares",
    "money": "money",
    "dollars": "money",
    "$": "money",
    "percent": "percent",
    "pct": "percent",
    "fraction": "fraction",
}


def calc_shares(  # noqa: PLR0913
    qty_type: str,
    q_eff: float,
    *,
    price: float,
    equity_base: float,
    cash_base: float,
    point_value: float = 1.0,
) -> float:
    qt = QTY_TYPE_MODES.get(str(qty_type or "shares").strip().lower())
    q = float(q_eff)
    px = float(price)
    if not np.isfinite(px):
        return 0.0
    if qt not in ("money", "percent", "fraction"):
        return float(max(0.0, q))  # a share count ignores the price (native c_limitneg_long)
    if px <= 0.0:
        return 0.0
    # WS3.4.a: value-based sizing divides the dollar budget by the contract NOTIONAL (price*point_value),
    # so a $X order buys X/(price*point_value) contracts. Default point_value=1.0 => byte-identical, and
    # the share-count ("shares") mode is untouched (no price/notional in its equation).
    pv = float(point_value)
    if not np.isfinite(pv) or pv <= 0.0:
        pv = 1.0
    notional_px = px * pv
    if qt == "money":
        sh = max(0.0, q) / notional_px
    elif qt == "percent":
        dollars = max(0.0, float(equity_base) * q)
        sh = dollars / notional_px
    else:  # fraction
        dollars = max(0.0, float(cash_base) * q)
        sh = dollars / notional_px
    return float(sh)


def price_reaches(price, level, above: bool):
    """Whether bar prices reach the levels of stop or limit orders, numbers or arrays: the one rule of entries and
    exits (kernel ``_reaches``, engine.rs ``reaches``). Bars are stored as float32, so a level counts as the price it
    is stored as: a stop at 9.79 is the bar price 9.789999961853027. The next float32 price is not it."""
    past = price >= level if above else price <= level
    return np.isfinite(price) & np.isfinite(level) & (past | (np.float64(np.float32(level)) == price))


def price_qualifies_limit(side_: int, price_: float, limit_px_: float) -> bool:
    return bool(price_reaches(price_, limit_px_, above=side_ < 0))


def price_qualifies_stop(side_: int, price_: float, stop_px_: float) -> bool:
    return bool(price_reaches(price_, stop_px_, above=side_ > 0))


def sanitize_limit_extra(limit_extra: float) -> float:
    if not np.isfinite(limit_extra):
        return 0.0
    return float(max(0.0, float(limit_extra)))


# A price within this relative distance of a tick is on it: 1.13 / 0.01 is 112.99999999999999,
# which must not floor to 1.12. Relative, so a cent grid at 130,000 (13e6 ticks, where one
# float step of the quotient is about 2e-9) still holds; the core's _ostep uses the same rule.
ORDER_TICK_TOLERANCE = 1e-12


def round_order_price(
    price: float,
    side: int,
    order_type: str,
    *,
    price_round_step_ge1: float,
    price_round_step_lt1: float,
) -> float:
    """Round stop/limit order prices conservatively to the configured tick step."""
    step = (
        float(price_round_step_ge1)
        if float(price) >= 1.0
        else float(price_round_step_lt1)
    )
    if step <= 0.0:
        return float(price)
    q = float(price) / step
    nearest = float(np.rint(q))
    if abs(q - nearest) <= ORDER_TICK_TOLERANCE * max(1.0, abs(q)):
        q = nearest
    if int(side) > 0:
        if order_type == "stop":
            return float(np.ceil(q) * step)
        return float(np.floor(q) * step)
    if order_type == "stop":
        return float(np.floor(q) * step)
    return float(np.ceil(q) * step)


def round_price_nearest_step(price: float, step: float) -> float:
    """Round to the nearest interval using RealTest's half-away-from-zero tie rule."""
    if not np.isfinite(price):
        return float(price)
    step_f = float(step)
    if not np.isfinite(step_f) or step_f <= 0.0:
        return float(price)
    with localcontext() as context:
        context.prec = 50
        price_decimal = Decimal(str(float(price)))
        step_decimal = Decimal(str(step_f))
        quotient = price_decimal / step_decimal
        if abs(quotient) % Decimal(1) == Decimal("0.5"):
            interval = quotient.to_integral_value(rounding=ROUND_HALF_UP)
            return float(interval * step_decimal)
    return float(np.round(float(price) / step_f) * step_f)


def realtest_default_tick(price: float) -> float:
    """RealTest's TickSize when a script states no PriceRound and no tick metadata exists:
    0.01 at or above 1, 0.0001 below (native control, RealTest)."""
    return 0.01 if abs(float(price)) >= 1.0 else 0.0001


PRICE_ROUND_MISSING_FALLBACKS = frozenset(
    {"ge1_0p01", "price_decimals", "ge1_0p01_price_decimals"}
)


def resolve_missing_price_round_step(
    bar_prices: tuple[object, ...], fallback: str
) -> float:
    """Resolve the documented RealTest PriceRound fallback from one raw bar."""
    if fallback not in PRICE_ROUND_MISSING_FALLBACKS:
        return 0.0
    finite: list[float] = []
    for value in bar_prices:
        try:
            numeric = abs(float(value))
        except Exception:
            # Pure profile policy over one raw bar: the values come straight from user data
            # and a hostile object's __float__ can raise anything. Whatever the conversion
            # does, a value that cannot become a finite float is simply not evidence for the
            # fallback decision — the test contract pins that this function never raises.
            continue
        if np.isfinite(numeric):
            finite.append(numeric)
    if fallback in {"ge1_0p01", "ge1_0p01_price_decimals"} and any(
        value >= 1.0 for value in finite
    ):
        return 0.01
    if fallback == "ge1_0p01":
        return 0.0
    max_decimals = 0
    for value in finite:
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        if "." in text:
            max_decimals = max(max_decimals, len(text.split(".", 1)[1]))
    return float(10.0 ** (-max_decimals)) if max_decimals else 0.0


def previous_completed_bar_values(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Each row's value of the symbol's previous completed bar (the last observed row before it);
    NaN before a symbol's first bar. A fill's volume caps and volume-priced costs read this, as the
    fill bar's own total volume is known only after that bar ends (D8)."""
    values = np.asarray(values, dtype=np.float64)
    rows = np.where(np.asarray(observed, dtype=np.bool_), np.arange(values.shape[0])[:, None], -1)
    last = np.full(values.shape, -1, dtype=np.int64)
    if values.shape[0] > 1:
        last[1:] = np.maximum.accumulate(rows, axis=0)[:-1]
    out = np.take_along_axis(values, np.maximum(last, 0), axis=0)
    out[last < 0] = np.nan
    return out


def apply_cost_bps(
    *, raw_px: float, side: int, is_entry: bool, cost_bps: float
) -> float:
    if not np.isfinite(raw_px):
        return float(raw_px)
    k = float(cost_bps) / 1e4
    if k == 0.0:
        return float(raw_px)
    if side > 0:
        return float(raw_px) * (1.0 + k) if is_entry else float(raw_px) * (1.0 - k)
    return float(raw_px) * (1.0 - k) if is_entry else float(raw_px) * (1.0 + k)


def exit_qty_closes_everything(exit_qty_ast: object) -> bool:
    """Whether an ExitQty formula always closes the whole position: none, or a
    constant fraction of at least 1 (the close clamps it to 1)."""
    if exit_qty_ast is None:
        return True
    ops = getattr(exit_qty_ast, "node_ops", None)
    if ops is None or len(ops) != 1 or int(ops[0]) != 1:  # codes.OP_CONST
        return False
    return float(exit_qty_ast.node_values[0]) >= 1.0


def route_slippage_slot(transaction_side: int, kind: int, fill_class: int,
                        raw_price: float, trigger_price: float) -> int:
    # kind: 0 market, 1 limit, 2 stop. class: 0 open, 1 intraday, 2 close.
    if kind == 0:
        return 1 if fill_class == 2 else 0
    slot = 2 if kind == 1 else 3
    if fill_class == 1:
        return slot
    if np.float32(raw_price) == np.float32(trigger_price):  # as the prices are stored: every cent price alike
        # Native's equality boundary uses the buy/sell comparison, rather than
        # symmetric stop/limit comparisons (C1 equality controls).
        if fill_class == 0:
            return slot if (kind == 2 and transaction_side > 0 or kind == 1 and transaction_side < 0) else 0
        return slot
    return 1 if fill_class == 2 else 0
