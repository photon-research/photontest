"""Weekly rotation over the shipped broad-ETF proxy universe.

Idea: Rotate toward the strongest members of a small liquid ETF universe.
Mechanism: Evaluate on the last trading day of each week, require price above
the 200-day moving average, and select the top K ETFs by 126-day ROC rank. A
weekly exit leaves the account in cash when no ETF passes the trend filter.
Knobs: The ETF symbols, top-K count, momentum lookback, trend lookback, and
weekly rebalance cadence are exposed in ``create_strategy``.
Not: A complete asset-class universe, a cash-equivalent guarantee, or a claim
that relative strength or the trend filter creates an edge.

The shipped ``liquid_etfs_daily`` fixture is a broad-ETF proxy (SPY, QQQ, IWM,
DIA, and EFA), not a full multi-asset dataset. The example uses it honestly so
the building block runs offline with the repository fixtures.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "DIA", "EFA"]
TOP_K = 2
MOMENTUM_LOOKBACK = 126
TREND_LOOKBACK = 200


def create_strategy(
    symbols: list[str] | None = None,
    top_k: int = TOP_K,
    momentum_lookback: int = MOMENTUM_LOOKBACK,
    trend_lookback: int = TREND_LOOKBACK,
) -> "AdvancedStrategy":
    """Create the weekly broad-ETF rotation strategy."""
    from photontest.advanced_strategy import AdvancedStrategy

    universe = list(DEFAULT_SYMBOLS if symbols is None else symbols)
    if not universe:
        raise ValueError("symbols must contain at least one ETF")
    if not 1 <= top_k <= len(universe):
        raise ValueError("top_k must be between 1 and the universe size")
    if momentum_lookback < 1 or trend_lookback < 1:
        raise ValueError("lookbacks must be positive")

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="WeeklyAssetClassRotation",
        side="long",
        entry_setup=(
            f"(EndOfWeek == 1) & (C > ma_{trend_lookback}) & "
            f"(#rank(roc_{momentum_lookback}) <= {top_k})"
        ),
        exit_rule="EndOfWeek == 1",
        setup_score=f"roc_{momentum_lookback}",
        max_positions=top_k,
        qty_type="percent",
        quantity=1.0 / top_k,
        indicators=["ma", "roc"],
    )
    strategy.symbols = universe
    return strategy
