"""DSLStrategyAdapter: wraps an AdvancedStrategy for ``run_backtest_protocol``.

The adapter carries the strategy and its identity/portfolio fields. It does not
compile or evaluate expressions: all-DSL protocol portfolios run on compiled
Photon V3 (``run_backtest_advanced_fast``).

Usage::

    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.dsl_strategy_adapter import DSLStrategyAdapter

    strat = AdvancedStrategy(name="test", side="long", ...)
    result = run_backtest_protocol(DSLStrategyAdapter(strat), data)
"""
from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy


class DSLStrategyAdapter:
    """Marks an AdvancedStrategy for the protocol entry point.

    ``run_backtest_protocol`` unwraps all-DSL portfolios to ``_strat`` and runs
    them on compiled Photon V3; mixed DSL/Python portfolios are refused.
    """

    def __init__(self, strategy: AdvancedStrategy) -> None:
        self._strat = strategy

    # --- Identity (read-only properties) ------------------------------------

    @property
    def name(self) -> str:
        return self._strat.name

    @property
    def side(self) -> str:
        return self._strat.side

    @property
    def group(self) -> str | None:
        return getattr(self._strat, "group", None)

    # --- Portfolio parameters -----------------------------------------------

    @property
    def max_positions(self) -> int:
        return self._strat.max_positions

    @property
    def max_setups(self) -> int | str | None:
        return getattr(self._strat, "max_setups", None)

    @property
    def qty_type(self) -> str:
        return self._strat.qty_type

    @property
    def quantity(self) -> float:
        return self._strat.quantity
