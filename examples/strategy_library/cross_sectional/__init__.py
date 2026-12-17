"""Cross-sectional equity strategy presets.

This package is reserved for ranked multi-symbol strategies where candidate
selection is part of the core example contract.
"""

from .top_n_momentum_large_cap import PORTFOLIO_CONFIG as TopNMomentumLargeCap
from .top_n_short_term_reversal import PORTFOLIO_CONFIG as TopNShortTermReversal

__all__ = ["TopNMomentumLargeCap", "TopNShortTermReversal"]
