"""Crypto ETF trend: one spot-bitcoin ETF, held only above its 200-day average.

Rules:
1. At the close compare the adjusted close with its 200-session simple average.
2. Enter after one close strictly above that average; fill at the next open.
3. Exit after one close at or below it; fill at the next open.
4. Long only, one position, 100% of the sleeve's base; cash earns no yield.
5. The traded instrument is a spot ETF, so there is no funding and no leverage.
Source: Faber (2007), https://mebfaber.com/white-papers/ (daily variant); this
module is that frozen rule pointed at a crypto ETF, nothing more.

The 200-day length and the one-day confirmation are **not fitted on crypto**.
They are the defaults of `single_asset/trend_filter.py`, frozen on other assets
before this sleeve existed, and they are deliberately left alone: on a bitcoin
history the same grid ranks 200/1 last of fifteen cells, so a tuned version of
this sleeve would look very different and much better in a backtest.

Short history, stated plainly: IBIT's first bar is 2024-01-11, so its first
valid signal is around 2024-10-25 and this sleeve has no long backtest. Earlier
bitcoin price history is **not** spliced in here. If you want to see the same
rule on a longer crypto series, run it on your own bitcoin bars and label the
result a proxy, because no spot bitcoin ETF existed to trade before 2024.
Features: symbol-agnostic trend reuse, next-open execution, short-history
handling. Adapt: supply your own adjusted daily bars for the ETF you can
actually buy.
"""
from __future__ import annotations

from examples.strategy_library._data import ETF_OPTIONS
from examples.strategy_library.single_asset import trend_filter

SYMBOLS = ["IBIT"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, ma_days=200, confirmation_days=1):
    """Delegate to the frozen trend recipe; this sleeve adds no new maths."""
    return trend_filter.prepare_data(data, ma_days=ma_days,
                                     confirmation_days=confirmation_days)


def create_strategy(symbol="IBIT"):
    strategy = trend_filter.create_strategy(symbol)
    strategy.name = f"CryptoETFTrend_{symbol}"
    return strategy


if __name__ == "__main__":
    import sys

    from examples.strategy_library._data import run_example

    run_example(sys.modules[__name__], SYMBOLS)
