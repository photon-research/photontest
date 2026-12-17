"""
Benchmark harness for time_index_guard overhead in advanced_fast.

Usage:
    python scripts/benchmarks/benchmark_time_index_guard.py --symbols 50 --days 252 --repeat 3
    python scripts/benchmarks/benchmark_time_index_guard.py --symbols 100 --days 504 --repeat 5 --modes off warn strict
"""
import argparse
import time
from statistics import mean

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_intraday_df(n_symbols: int, n_days: int, bars_per_day: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    trading_days = pd.bdate_range("2020-01-02", periods=n_days)
    offsets = pd.timedelta_range("9:30:00", periods=bars_per_day, freq="1h")
    timestamps = [day + off for day in trading_days for off in offsets]
    rows = []
    for s in range(n_symbols):
        sym = f"S{s:03d}"
        price = 100.0 + np.cumsum(rng.normal(0, 0.2, size=len(timestamps)))
        high = price + rng.uniform(0.0, 0.3, size=len(timestamps))
        low = price - rng.uniform(0.0, 0.3, size=len(timestamps))
        openp = price + rng.normal(0, 0.05, size=len(timestamps))
        high = np.maximum(high, openp)
        low = np.minimum(low, openp)
        vol = rng.integers(1000, 5000, size=len(timestamps))
        for i, t in enumerate(timestamps):
            rows.append((t, sym, openp[i], high[i], low[i], price[i], vol[i]))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def make_strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="bench_guard",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 3",
        max_positions=5,
        qty_type="percent",
        quantity=0.2,
    )


def bench_mode(df: pd.DataFrame, strat: AdvancedStrategy, mode: str, repeat: int) -> list[float]:
    timings = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        run_backtest_advanced_fast(
            strat,
            df,
            initial_capital=100000.0,
            options={
                "timeframe": "1h",
                "time_index_guard": mode,
            },
        )
        timings.append(time.perf_counter() - t0)
    return timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=50)
    ap.add_argument("--days", type=int, default=252)
    ap.add_argument("--bars-per-day", type=int, default=7)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["off", "warn", "strict"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = make_intraday_df(args.symbols, args.days, args.bars_per_day, seed=args.seed)
    strat = make_strategy()

    # Warmup JIT/compile path once for cleaner timings.
    run_backtest_advanced_fast(
        strat,
        df,
        initial_capital=100000.0,
        options={"timeframe": "1h", "time_index_guard": "off"},
    )

    results: dict[str, list[float]] = {}
    for mode in args.modes:
        results[mode] = bench_mode(df, strat, mode, repeat=args.repeat)

    base = mean(results.get("off", [1.0]))
    print(f"Dataset: symbols={args.symbols}, days={args.days}, bars/day={args.bars_per_day}, rows={len(df):,}")
    print("Mode      Mean(s)   Min(s)   Max(s)   Overhead_vs_off")
    for mode in args.modes:
        vals = results[mode]
        m = mean(vals)
        ratio = (m / base - 1.0) * 100.0 if base > 0 else 0.0
        suffix = "baseline" if mode == "off" else f"{ratio:+.2f}%"
        print(f"{mode:<8} {m:>7.3f}  {min(vals):>7.3f}  {max(vals):>7.3f}  {suffix}")


if __name__ == "__main__":
    main()
