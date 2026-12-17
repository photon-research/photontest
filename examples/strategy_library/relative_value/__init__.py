"""Relative-value strategy presets.

These examples are deliberately scoped to simple, auditable cross-symbol ideas
such as ETF ratio or spread reversion, not broad stat-arb frameworks.
"""

from .etf_pairs_reversion import PORTFOLIO_CONFIG as ETFPairsReversion

__all__ = ["ETFPairsReversion"]
