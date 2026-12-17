"""Daily 200-day trend filter on SPY (and continuous-ES signal recipe).

Rules:
1. At the close compare adjusted close with its 200-session simple average.
2. Enter after N consecutive closes strictly above the average; default N=1.
3. Exit after N consecutive closes at or below the average; default N=1.
4. Both orders fill next open; hold one long position, otherwise zero-yield cash.
5. Size 100% of equity on entry; ES uses point value 50 and whole contracts.
Source: Faber (2007), https://mebfaber.com/white-papers/ (daily variant).
Features: next-open execution, benchmark overlay, MA/confirmation sensitivity.
Adapt: change MA length/confirmation count and supply your own adjusted data.
ES also requires verified raw-price and continuous-roll economics, not root splices.
"""
from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import ETF_OPTIONS

SYMBOLS = ["SPY", "ES"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, ma_days=200, confirmation_days=1):
    if ma_days < 1 or confirmation_days < 1:
        raise ValueError("lookbacks must be positive")
    result = data.sort_index().copy()
    for _, group in result.groupby(level="symbol", sort=False):
        close = group["signal_C" if "signal_C" in group else "C"]
        average = close.rolling(ma_days).mean()
        above = (close > average) & average.notna()
        below = (close <= average) & average.notna()
        result.loc[group.index, "b2_entry"] = above.rolling(confirmation_days).sum().eq(confirmation_days).astype(float)
        result.loc[group.index, "b2_exit"] = below.rolling(confirmation_days).sum().eq(confirmation_days).astype(float)
    return result


def create_strategy(symbol="SPY"):
    return AdvancedStrategy(name=f"Trend_{symbol}", symbols=[symbol], side="long",
        entry_setup="b2_entry > 0", exit_rule="b2_exit > 0",
        max_positions=1, qty_type="percent", quantity=1.0,
        entry_time="next_open", exit_time="next_open")


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
