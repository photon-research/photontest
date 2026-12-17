"""IBS mean reversion: QQQ and a continuous-NQ signal recipe.

Rules:
1. At today's close compute IBS=(close-low)/(high-low); a zero range has no entry.
2. Buy at that close when IBS < 0.2, explicitly using this_close execution.
3. Exit at today's close when close > the highest high of the prior N sessions.
4. Long only, one position; size to 100% equity on entry; cash earns no yield.
5. NQ needs adjusted signal OHLC, raw notional/costs, point value 20 and whole contracts.
Source: Pagonidis, The IBS Effect (2013/2014); this exit is the brief's variant.
Features: explicit close orders, one-position sizing, ETF/futures comparison.
Adapt: supply your own bars; vary threshold and prior-high lookback, never timing.
Continuous futures must include verified roll economics; raw root splices alone
are not valid PnL inputs. Sizing/cost conventions are documented in RESULTS.md.
"""
from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import ETF_OPTIONS

SYMBOLS = ["QQQ", "NQ"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, exit_lookback=1):
    if exit_lookback < 1:
        raise ValueError("exit_lookback must be positive")
    result = data.sort_index().copy()
    for _, group in result.groupby(level="symbol", sort=False):
        prefix = "signal_" if "signal_C" in group else ""
        c, h, l = (group[prefix + field] for field in ("C", "H", "L"))
        result.loc[group.index, "b2_ibs"] = (c-l) / (h-l).where(h > l)
        result.loc[group.index, "b2_exit"] = (c > h.shift(1).rolling(exit_lookback).max()).astype(float)
    return result


def create_strategy(symbol="QQQ", threshold=0.2):
    return AdvancedStrategy(name=f"IBS_{symbol}", symbols=[symbol], side="long",
        entry_setup=f"b2_ibs < {threshold}", exit_rule="b2_exit > 0",
        max_positions=1, qty_type="percent", quantity=1.0,
        entry_time="this_close", exit_time="this_close")


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
