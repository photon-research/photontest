"""Photon-first yfinance walkthrough.

This example demonstrates how to load network data with ``load_yfinance`` and
run declarative ``AdvancedStrategy`` backtests on the default Photon engine.

Important gotchas:
- This is a provider-coupled research example, so it should remain outside the
    hermetic smoke cohort even after modernization.
- Keep the example focused on data-source usage; avoid reintroducing older
    single-strategy engine APIs here.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from photontest import AdvancedStrategy, load_yfinance, run_backtest_advanced_fast


ENGINE_OPTIONS = {"engine": "photon"}


def _run_strategy(strategy: AdvancedStrategy, df, initial_capital: float, label: str):
        results = run_backtest_advanced_fast(
                strategy,
                df,
                initial_capital=initial_capital,
                options=ENGINE_OPTIONS,
        )

        print(f"=== {label} ===")
        print(f"Number of trades: {len(results.get('trades') or [])}")
        print(f"Initial capital: ${initial_capital:,.2f}")
        print(f"Final equity: ${float(results['final_equity']):,.2f}")
        print(f"Total return: {(float(results['final_equity']) / initial_capital - 1) * 100:.2f}%")
        print()
        return results


def moving_average_crossover_strategy():
    """Simple moving-average trend strategy on AAPL."""
    df = load_yfinance("AAPL", period="1y")
    print(f"Loaded {len(df)} days of AAPL data")

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="aapl_ma_trend",
        side="long",
        entry_setup="ma_10 > ma_50",
        exit_rule="ma_10 < ma_50",
        qty_type="percent",
        quantity=0.95,
        max_positions=1,
        indicators=["ma"],
    )
    return _run_strategy(strategy, df, initial_capital=100000.0, label="Moving Average Trend Strategy (AAPL)")


def rsi_mean_reversion_strategy():
    """RSI mean reversion strategy on QQQ."""
    df = load_yfinance("QQQ", period="6mo")
    print(f"Loaded {len(df)} days of QQQ data")

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="qqq_rsi_mean_reversion",
        side="long",
        entry_setup="rsi_14 < 30",
        exit_rule="rsi_14 > 70",
        qty_type="percent",
        quantity=0.8,
        max_positions=1,
        indicators=["rsi"],
    )
    return _run_strategy(strategy, df, initial_capital=50000.0, label="RSI Mean Reversion Strategy (QQQ)")


def crypto_momentum_strategy():
    """Momentum strategy on Bitcoin."""
    df = load_yfinance("BTC-USD", period="3mo")
    print(f"Loaded {len(df)} days of BTC data")

    if len(df.dropna()) < 30:
        print("Not enough data for crypto strategy")
        return None

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="btc_momentum",
        side="long",
        entry_setup="(((C / C[5]) - 1) > 0.05) & (((C / C[20]) - 1) > 0)",
        exit_rule="(((C / C[5]) - 1) < -0.03) | (((C / C[20]) - 1) < -0.1)",
        qty_type="percent",
        quantity=0.7,
        max_positions=1,
    )
    return _run_strategy(strategy, df, initial_capital=25000.0, label="Crypto Momentum Strategy (BTC-USD)")


def compare_multiple_stocks():
    """Compare one Photon breakout template across multiple stocks."""
    print("=== Multi-Stock Comparison ===")
    
    symbols = ["AAPL", "MSFT", "GOOGL", "TSLA"]
    results_summary = []
    
    for symbol in symbols:
        try:
            df = load_yfinance(symbol, period="6mo")

            strategy = AdvancedStrategy(
                slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
                name=f"{symbol.lower()}_breakout",
                side="long",
                entry_setup="(C > ma_20 * 1.02) & (C > C[1])",
                exit_rule="C < ma_20",
                qty_type="percent",
                quantity=1.0,
                max_positions=1,
                indicators=["ma"],
            )

            results = run_backtest_advanced_fast(
                strategy,
                df,
                initial_capital=10000.0,
                options=ENGINE_OPTIONS,
            )

            return_pct = (float(results['final_equity']) / 10000.0 - 1.0) * 100.0
            
            results_summary.append({
                'symbol': symbol,
                'trades': len(results['trades']),
                'final_equity': results['final_equity'],
                'return_pct': return_pct
            })
            
        except Exception as exc:
            print(f"Error with {symbol}: {exc}")
    
    # Print comparison
    print(f"{'Symbol':<8} {'Trades':<8} {'Final Equity':<15} {'Return %':<10}")
    print("-" * 45)
    for result in results_summary:
        print(f"{result['symbol']:<8} {result['trades']:<8} ${result['final_equity']:<14,.2f} {result['return_pct']:<9.2f}%")
    
    print()


if __name__ == "__main__":
    print("PhotonTest YFinance Data Source Examples")
    print("=" * 50)
    
    # Run different strategy examples
    moving_average_crossover_strategy()
    rsi_mean_reversion_strategy()
    crypto_momentum_strategy()
    compare_multiple_stocks()
    
    print("All examples completed!")
    print("\nNote: These are educational examples. Past performance doesn't predict future results.")
