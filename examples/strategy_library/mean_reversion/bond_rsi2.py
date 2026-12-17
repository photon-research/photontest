"""TLT RSI(2) dip buying (Connors-style brief variant).

Rules:
1. Compute native Wilder RSI(2) from TLT's completed daily closes.
2. Buy when RSI(2) < 20 and close > SMA(200), explicitly at today's close.
3. Exit when RSI(2) > 50, also explicitly at today's close.
4. No time stop or pyramiding; the 200-day filter applies only to entry.
5. Size toward 100% equity on entry; cash earns no yield; no leverage.
Source: Larry Connors, How To Enter and Exit a Position on the Close (2009),
https://tradingmarkets.com/recent/how_to_enter_and_exit_a_position_on_the_close-677551
That source includes SMA(200); TLT and the 20/50 thresholds are the brief variant.
Features: native RSI, strict thresholds, explicit close execution, cash sizing.
Adapt: entry_threshold and exit_threshold; supply your own TLT bars. A close
signal/fill is an explicit backtest auction assumption, not a latency guarantee.
Costs: 1 bp per side using B2's adverse execution-price convention.
"""
from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import ETF_OPTIONS

SYMBOLS = ["TLT"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data):
    result = data.loc[(slice(None), SYMBOLS), :].sort_index().copy()
    result["b6_sma200"] = result.C.rolling(200).mean()  # Full-window warmup.
    return result


def create_strategy(symbol="TLT", entry_threshold=20, exit_threshold=50):
    if not 0 < entry_threshold < exit_threshold < 100:
        raise ValueError("Require 0 < entry_threshold < exit_threshold < 100")
    return AdvancedStrategy(name="BondRSI2", symbols=[symbol], side="long",
        entry_setup=f"(RSI(C, 2) < {entry_threshold}) & (C > b6_sma200)",
        exit_rule=f"RSI(C, 2) > {exit_threshold}",
        max_positions=1, qty_type="percent", quantity=1.0,
        entry_time="this_close", exit_time="this_close")


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
