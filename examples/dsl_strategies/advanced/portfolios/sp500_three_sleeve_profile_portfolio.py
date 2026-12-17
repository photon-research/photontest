"""PIT S&P 500 three-sleeve portfolio for profiling and larger-universe smoke tests.

This example combines three complementary long-only sleeves on the point-in-time
S&P 500 universe:

1. MR_LimitRevert
   - Short-horizon mean reversion.
   - Uses intraday limit entries on oversold pullbacks.
   - Exits when the close clears the prior bar's high, or on a fast time stop.

2. Monthly_MomentumTop10
   - Monthly cross-sectional momentum rotation into the top 10 stocks.
   - Uses a simple range-based volatility proxy in ``quantity_expr`` so more
     volatile names get smaller weights and calmer names can run larger.

3. Trend_Reentry
     - Medium-term trend re-entry sleeve with stop entries.
     - Chosen because it adds a distinct order path and holding profile versus the
         first two sleeves, while performing materially better than a naive breakout
         sleeve on the PIT benchmark used during validation.

Default data mode uses flexdata with PIT membership (selection-bias-free).
An explicit fixture mode is also provided for stable, offline smoke tests and
profiling runs, but that fixture is a frozen-membership benchmark rather than a
true PIT universe.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

import argparse
import cProfile
import io
from pathlib import Path
import pstats
import time
from typing import Iterable

import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.data import load_flexdata
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics.reporting import calculate_metrics


ROOT = Path(__file__).resolve().parents[4]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "data" / "sp500_daily_clean.parquet"
DEFAULT_START = "2018-01-01"
DEFAULT_END = "2024-12-31"
DEFAULT_CAPITAL = 1_000_000.0


def build_strategies() -> list[AdvancedStrategy]:
    return [
        AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name="MR_LimitRevert",
            side="long",
            entry_setup="RSI(3) < 15 & ROC(3) < -0.04 & C > MA(C, 150)",
            entry_limit="C - 0.25 * ATR(10)",
            exit_rule="C > H[1] | RSI(3) > 55 | bars_held >= 5",
            exit_stop="fill_price * 0.94",
            setup_score="-RSI(3)",
            max_positions=8,
            qty_type="percent",
            quantity=0.04,
        ),
        AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name="Monthly_MomentumTop10",
            side="long",
            entry_setup="EndOfMonth == 1 & C > MA(C, 200) & ROC(252) > 0",
            exit_rule="EndOfMonth == 1",
            exit_stop="fill_price * 0.92",
            setup_score="0.7 * ROC(252) + 0.3 * ROC(126)",
            max_positions=10,
            qty_type="percent",
            quantity=0.06,
            quantity_expr=(
                "min(0.14, max(0.03, 0.10 / 10 / max(0.12, (H - L) / C * 7.9373)))"
            ),
        ),
        AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name="Trend_Reentry",
            side="long",
            entry_setup="C > MA(C, 200) & ROC(126) > 0 & RSI(3) < 30",
            entry_stop="H[1] * 1.003",
            exit_rule="C < MA(C, 100) | bars_held >= 30",
            exit_stop="fill_price * 0.93",
            setup_score="ROC(126)",
            max_positions=8,
            qty_type="percent",
            quantity=0.05,
        ),
    ]


def default_engine_options(strategies: Iterable[AdvancedStrategy]) -> dict:
    names = [strategy.name for strategy in strategies]
    return {
        "engine": "photon",
        "use_arrays_single": True,
        "use_arrays_multi": True,
        "shared_cash": True,
        "shared_indicators": True,
        "stats_groups": {
            "LongBook": {
                "members": names,
                "max_same_symbol": 1,
            }
        },
    }


def load_sp500_data(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    *,
    data_mode: str = "flexdata",
    sync: bool = False,
) -> pd.DataFrame:
    if data_mode == "flexdata":
        df = load_flexdata(
            universe="sp500",
            start=start,
            end=end,
            sync=sync,
            membership="column",
            realtime=False,
        )
        keep_cols = [col for col in ("O", "H", "L", "C", "V", "is_in_universe") if col in df.columns]
        return df[keep_cols].sort_index()

    if data_mode == "fixture":
        if not FIXTURE_PATH.exists():
            raise FileNotFoundError(f"Fixture cache not found: {FIXTURE_PATH}")
        df = pd.read_parquet(FIXTURE_PATH)
        dates = df.index.get_level_values("date")
        mask = (dates >= start) & (dates <= end)
        return df.loc[mask].sort_index()

    raise ValueError(f"Unknown data_mode={data_mode!r}; expected 'flexdata' or 'fixture'")


def load_spy_benchmark(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    *,
    sync: bool = False,
) -> dict:
    df = load_flexdata("SPY", start=start, end=end, sync=sync, realtime=False)
    close = df.xs("SPY", level="symbol")["C"].astype(float)
    equity = DEFAULT_CAPITAL * (close / float(close.iloc[0]))
    return {
        "strategy_name": "SPY_Benchmark",
        "bar_dates": list(equity.index),
        "equity_curve": equity.tolist(),
        "initial_capital": DEFAULT_CAPITAL,
        "final_equity": float(equity.iloc[-1]),
        "trades": [],
    }


def run_portfolio(
    df: pd.DataFrame,
    *,
    initial_capital: float = DEFAULT_CAPITAL,
    engine_options: dict | None = None,
) -> list[dict]:
    strategies = build_strategies()
    options = engine_options or default_engine_options(strategies)
    results = run_backtest_advanced_fast(strategies, df, initial_capital=initial_capital, options=options)
    if not isinstance(results, list) or len(results) != len(strategies) + 1:
        raise RuntimeError(f"Unexpected result shape from run_backtest_advanced_fast: {type(results)!r}")
    return results


def run_standalone_checks(
    df: pd.DataFrame,
    *,
    initial_capital: float = DEFAULT_CAPITAL,
) -> list[dict]:
    options = {
        "engine": "photon",
        "use_arrays_single": True,
        "use_arrays_multi": True,
        "shared_indicators": True,
    }
    return [
        run_backtest_advanced_fast(strategy, df, initial_capital=initial_capital, options=options)
        for strategy in build_strategies()
    ]


def split_results(results: list[dict]) -> tuple[list[dict], dict]:
    by_name = {row.get("strategy_name"): row for row in results}
    sleeve_names = ("MR_LimitRevert", "Monthly_MomentumTop10", "Trend_Reentry")
    missing = [name for name in (*sleeve_names, "PORTFOLIO") if name not in by_name]
    if missing:
        raise RuntimeError(f"Missing named portfolio result rows: {missing}")
    sleeves = [by_name[name] for name in sleeve_names]
    portfolio = by_name["PORTFOLIO"]
    return sleeves, portfolio


def _summary_row(
    label: str,
    result: dict,
    *,
    section: str,
    periods_per_year: int,
) -> dict:
    metrics = calculate_metrics(result, periods_per_year=periods_per_year)
    trades = result.get("trades", [])
    initial_capital = float(result.get("initial_capital", DEFAULT_CAPITAL) or DEFAULT_CAPITAL)
    final_equity = float(result.get("final_equity", initial_capital) or initial_capital)
    total_return = final_equity / initial_capital - 1.0 if initial_capital > 0 else 0.0
    avg_exp = metrics.get("AvgExp")
    max_exp = metrics.get("MaxExp")
    if section != "standalone" or label in {"PORTFOLIO", "SPY_Benchmark"}:
        avg_exp = None
        max_exp = None
    return {
        "Section": section,
        "Name": label,
        "Trades": len(trades),
        "Symbols": len({trade.get("symbol") for trade in trades if trade.get("symbol") is not None}),
        "FinalEquity": final_equity,
        "TotalReturn": total_return,
        "CAGR": float(metrics.get("ROR", 0.0) or 0.0),
        "Sharpe": float(metrics.get("Sharpe", 0.0) or 0.0),
        "MaxDD": float(metrics.get("MaxDD", 0.0) or 0.0),
        "AvgExp": None if avg_exp is None else float(avg_exp),
        "MaxExp": None if max_exp is None else float(max_exp),
    }


def summarize_results(
    results: list[dict],
    *,
    periods_per_year: int = 252,
    benchmark_result: dict | None = None,
    standalone_results: list[dict] | None = None,
) -> pd.DataFrame:
    sleeves, portfolio = split_results(results)
    rows: list[dict] = []

    for item in sleeves:
        rows.append(
            _summary_row(
                item.get("strategy_name", item.get("name", "?")),
                item,
                section="shared",
                periods_per_year=periods_per_year,
            )
        )

    rows.append(_summary_row("PORTFOLIO", portfolio, section="shared", periods_per_year=periods_per_year))

    if benchmark_result is not None:
        rows.append(_summary_row("SPY_Benchmark", benchmark_result, section="benchmark", periods_per_year=periods_per_year))

    if standalone_results:
        for item in standalone_results:
            rows.append(
                _summary_row(
                    item.get("strategy_name", item.get("name", "?")),
                    item,
                    section="standalone",
                    periods_per_year=periods_per_year,
                )
            )

    return pd.DataFrame(rows)


def format_comparison(summary: pd.DataFrame) -> str | None:
    shared = summary[(summary["Section"] == "shared") & (summary["Name"] == "PORTFOLIO")]
    benchmark = summary[(summary["Section"] == "benchmark") & (summary["Name"] == "SPY_Benchmark")]
    if shared.empty or benchmark.empty:
        return None
    portfolio_row = shared.iloc[0]
    benchmark_row = benchmark.iloc[0]
    cagr_delta = float(portfolio_row["CAGR"] - benchmark_row["CAGR"])
    sharpe_delta = float(portfolio_row["Sharpe"] - benchmark_row["Sharpe"])
    drawdown_delta = float(portfolio_row["MaxDD"] - benchmark_row["MaxDD"])
    return (
        "Portfolio vs SPY: "
        f"CAGR {cagr_delta:+.3f}, "
        f"Sharpe {sharpe_delta:+.3f}, "
        f"MaxDD {drawdown_delta:+.3f}"
    )


def profiled_portfolio_run(
    df: pd.DataFrame,
    *,
    initial_capital: float,
    profile: bool,
    profile_top: int,
) -> tuple[list[dict], float, str | None]:
    if not profile:
        t0 = time.perf_counter()
        results = run_portfolio(df, initial_capital=initial_capital)
        return results, time.perf_counter() - t0, None

    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    results = run_portfolio(df, initial_capital=initial_capital)
    profiler.disable()
    elapsed = time.perf_counter() - t0

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(profile_top)
    return results, elapsed, stream.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    parser.add_argument("--data-mode", choices=["flexdata", "fixture"], default="flexdata")
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Allow flexdata sync/downloads in flexdata mode (default is offline sync=False).",
    )
    parser.add_argument(
        "--standalone-checks",
        action="store_true",
        help="Also run each sleeve standalone and print a sanity-check section with exposure metrics.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile the shared portfolio run with cProfile and print the hottest functions.",
    )
    parser.add_argument(
        "--profile-top",
        type=int,
        default=15,
        help="Number of cProfile rows to print when --profile is enabled.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.data_mode == "fixture":
        print("Using frozen-membership fixture cache for a stable offline benchmark run.")
    else:
        print("Using flexdata PIT S&P 500 universe (selection-bias-free).")

    df = load_sp500_data(args.start, args.end, data_mode=args.data_mode, sync=args.sync)
    benchmark_result = None
    if args.data_mode == "flexdata":
        try:
            benchmark_result = load_spy_benchmark(args.start, args.end, sync=args.sync)
        except Exception as exc:
            print(f"SPY benchmark unavailable: {exc}")

    results, elapsed, profile_text = profiled_portfolio_run(
        df,
        initial_capital=args.capital,
        profile=args.profile,
        profile_top=args.profile_top,
    )
    standalone_results = run_standalone_checks(df, initial_capital=args.capital) if args.standalone_checks else None
    summary = summarize_results(
        results,
        benchmark_result=benchmark_result,
        standalone_results=standalone_results,
    )

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(summary.to_string(index=False))
    print(f"RuntimeSec: {elapsed:.3f}")

    comparison = format_comparison(summary)
    if comparison:
        print(comparison)

    if profile_text:
        print("\nProfile Top Functions:")
        print(profile_text.rstrip())


if __name__ == "__main__":
    main()