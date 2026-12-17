#!/usr/bin/env python
"""Run all S&P 500 strategies and print a performance comparison table.

Data: the repository cache is a frozen-cohort fixture, not PIT evidence.
Without that fixture, read the offline FlexData PIT union with a membership
column. Do not forward-fill dead symbols; entries require current membership.
Close decisions fill next open; 1 bp/side discovery costs are educational.

Usage:
    python examples/dsl_strategies/advanced/daily/run_sp500_strategies.py
"""
import sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
SCRIPT_DIR = Path(__file__).parent.resolve()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics.reporting import calculate_metrics

CACHE_PATH = Path(__file__).resolve().parents[4] / "tests/fixtures/data/sp500_daily_clean.parquet"
START, END = "2018-01-01", "2024-12-31"
CAP = 1_000_000
OPTS = {"use_arrays_single": True, "use_arrays_multi": True}


def load_sp500_data():
    """Load SP500 data from cache or download via flexdata."""
    if CACHE_PATH.exists():
        df = pd.read_parquet(CACHE_PATH)
        print(f"Loaded frozen-cohort fixture (not PIT): {df.index.get_level_values('symbol').nunique()} symbols")
        return df
    print("Reading offline SP500 PIT union via flexdata...")
    from photontest.data import load_flexdata
    return load_flexdata(universe="sp500", start=START, end=END, sync=False,
                         membership="column", realtime=False).sort_index()



def run_all():
    from sp500_momentum_rotation import strategy as s1
    from sp500_rsi_meanrev import strategy as s2
    from sp500_low_vol_momentum import strategy as s3
    df = load_sp500_data()
    configs = [
        ("SP500 Momentum Rotation", s1),
        ("SP500 RSI(2) Mean Reversion", s2),
        ("SP500 Low-Vol Momentum", s3),
    ]
    rows = []
    pit = "is_in_universe" in df.columns
    identity = "PIT membership column; entries gated" if pit else "frozen-cohort fixture; NOT PIT"
    print(identity)
    from copy import deepcopy
    for name, source_strategy in configs:
        strat = deepcopy(source_strategy)
        strat.slippage = "0.0001 * fill_price"
        if pit:
            strat.entry_setup = f"is_in_universe & ({strat.entry_setup})"
        print(f"\nRunning {name}...")
        t0 = time.time()
        result = run_backtest_advanced_fast(strat, df, initial_capital=CAP, options=OPTS)
        elapsed = time.time() - t0
        m = calculate_metrics(result, periods_per_year=252)
        trades = result["trades"]
        ror_pct = (m.get("ROR") or 0) * 100
        maxdd = abs(m.get("MaxDD", 0))
        sym_count = len({t["symbol"] for t in trades})
        print(f"  {elapsed:.0f}s | {len(trades)} trades | native ROR={ror_pct:+.1f}% | "
              f"MaxDD={maxdd:.1f}% | Sharpe={m.get('Sharpe', 0):.2f}")
        rows.append({
            "Strategy": name, "Native ROR%": ror_pct, "MaxDD%": maxdd,
            "ROR/MDD": ror_pct / maxdd if maxdd > 0 else 0,
            "Sharpe": m.get("Sharpe", 0), "Sortino": m.get("Sortino", 0),
            "PF": m.get("ProfitFactor", 0), "Win%": m.get("PctWins", 0) * 100,
            "SQN": m.get("TharpSQN", 0), "Trades": len(trades), "Syms": sym_count,
            "Final$": result["final_equity"], "Time": f"{elapsed:.0f}s",
        })
    print("\n" + "=" * 130)
    print(f"S&P 500 Strategy Performance — {START[:4]} to {END[:4]} "
          f"(daily, ${CAP/1e6:.0f}M initial, {identity}, 1 bp/side)")
    print("=" * 130)
    tbl = pd.DataFrame(rows).set_index("Strategy")
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.2f}".format)
    print(tbl.to_string())


if __name__ == "__main__":
    run_all()
