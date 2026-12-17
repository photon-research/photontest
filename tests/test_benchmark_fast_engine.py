import time
import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_synth_df(n_symbols: int, n_days: int, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(n_symbols):
        sym = f"S{s:03d}"
        price = 100.0 + np.cumsum(rng.normal(0, 0.3, size=n_days))
        openp = price + rng.normal(0, 0.1, size=n_days)
        high = np.maximum(openp, price) + rng.uniform(0.0, 0.5, size=n_days)
        low = np.minimum(openp, price) - rng.uniform(0.0, 0.5, size=n_days)
        vol = rng.integers(1000, 5000, size=n_days)
        for i, d in enumerate(dates):
            rows.append((d, sym, openp[i], high[i], low[i], price[i], vol[i]))
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    return df


def build_strategies(n: int) -> list[AdvancedStrategy]:
    out = []
    for i in range(n):
        s = AdvancedStrategy(
            name=f"strat_{i}",
            side="long",
            entry_setup="C > C[1]",
            exit_rule="C < C[1]",
            max_positions=5,
            qty_type="percent",
            quantity=0.1,
        )
        out.append(s)
    return out


def run_case(symbols: int, days: int, strats: int) -> float:
    df = make_synth_df(symbols, days)
    strategies = build_strategies(strats)
    t0 = time.perf_counter()
    run_backtest_advanced_fast(strategies, df, options={"use_arrays_multi": True})
    dt = time.perf_counter() - t0
    print(f"FAST benchmark: symbols={symbols}, days={days}, strats={strats} -> {dt:.3f}s")
    return dt


def test_fast_engine_benchmarks_smoke():
    # Moderate cases to fit CI time and extrapolate
    t1 = run_case(10, 300, 3)
    t2 = run_case(20, 300, 5)
    # Extrapolation to 100 symbols, 1260 days, 20 strategies (rough linear assumption)
    # Scale factors relative to second run
    scale = (100/20) * (1260/300) * (20/5)
    est = t2 * scale
    print(f"Estimated time for 100x1260x20 ~ {est:.1f}s (scale={scale:.2f}x)")
    # Smoke assertions only; the goal is to print times, not to enforce hard limits
    assert t1 > 0 and t2 > 0
