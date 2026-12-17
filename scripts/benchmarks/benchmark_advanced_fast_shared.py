"""
Synthetic benchmark for engine_advanced_fast with shared indicators.

Runs a few strategies over a generated 5y×100 universe and measures runtime.
No network or pandas in the hot path. Toggle shared indicators and workers.

Usage:
  python -m scripts.benchmarks.benchmark_advanced_fast_shared
"""
import time
import numpy as np
import pandas as pd

from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.advanced_strategy import AdvancedStrategy


def make_synth_df(days=1260, symbols=100, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2018-01-01', periods=days, freq='B')
    recs = []
    for s in range(symbols):
        sym = f"S{s:03d}"
        # Price path
        rets = rng.normal(0.0003, 0.02, size=days)
        px = 100.0 * np.exp(np.cumsum(rets))
        O = px * (1 + rng.normal(0, 0.001, size=days))
        H = px * 1.01
        L = px * 0.99
        C = px
        V = rng.integers(1_000_000, 5_000_000, size=days)
        df_s = pd.DataFrame({"O": O, "H": H, "L": L, "C": C, "V": V}, index=dates)
        df_s["symbol"] = sym
        recs.append(df_s)
    df = pd.concat(recs, axis=0)
    df.index.name = 'date'
    return df.reset_index().set_index(['date', 'symbol']).sort_index()


def main():
    df = make_synth_df()

    # A couple of simple strategies using shared indicators
    s1 = AdvancedStrategy(
        name="mr_long",
        side="long",
        entry_setup="(C < ma_20) & (rsi_14 < 40)",
        exit_rule="(C > ma_20) | (bars_held >= 10)",
        max_positions=10,
        qty_type="percent",
        quantity=0.1,
    )
    s2 = AdvancedStrategy(
        name="mom_long",
        side="long",
        entry_setup="(roc_5 > 0) & (C > ema_20)",
        exit_rule="(roc_5 < 0) | (bars_held >= 15)",
        max_positions=10,
        qty_type="percent",
        quantity=0.1,
    )

    opts = {
        'use_arrays_multi': True,
        'shared_indicators': True,
        'parallel_indicators': False,  # flip to True if parallel added later
        'max_workers': None,
    }

    start = time.time()
    res = run_backtest_advanced_fast([s1, s2], df, initial_capital=100_000.0, options=opts)
    dur = time.time() - start
    print(f"Completed {len(res)} strategies in {dur:.2f}s. Final equities: {[r['final_equity'] for r in res]}")


if __name__ == '__main__':
    main()

