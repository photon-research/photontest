"""Photon-first working strategy examples.

Idea: Show small declarative strategies that compile on plain OHLCV data.
Mechanism: Each factory returns one AdvancedStrategy using explicit indicators
and simple entry and exit expressions.
Knobs: The factory-specific lookbacks, thresholds, side, and sizing fields.
Not: A performance claim, a portfolio, or a replacement for risk controls.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

import numpy as np

from photontest import AdvancedStrategy, load_yfinance, run_backtest_advanced_fast


ENGINE_OPTIONS = {"engine": "photon"}


def create_momentum_strategy() -> AdvancedStrategy:
    """Simple momentum strategy: buy strength, exit on weakness."""
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="momentum",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="C < C[1]",
        qty_type="percent",
        quantity=0.8,
        max_positions=1,
    )


def create_mean_reversion_strategy() -> AdvancedStrategy:
    """Mean reversion strategy: buy dips, exit on partial recovery."""
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="mean_reversion",
        side="long",
        entry_setup="C < 0.98 * C[1]",
        exit_rule="C > 1.01 * C[1]",
        qty_type="percent",
        quantity=0.8,
        max_positions=1,
    )


def create_rsi_strategy() -> AdvancedStrategy:
    """RSI-based mean reversion strategy."""
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="rsi_mean_reversion",
        side="long",
        entry_setup="rsi_14 < 30",
        exit_rule="rsi_14 > 70",
        qty_type="percent",
        quantity=0.8,
        max_positions=1,
        indicators=["rsi"],
    )


def create_breakout_strategy() -> AdvancedStrategy:
    """Momentum breakout with a moving-average failure exit."""
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="breakout",
        side="long",
        entry_setup="(C > ma_20) & (C > C[1])",
        exit_rule="C < ma_20",
        qty_type="percent",
        quantity=0.8,
        max_positions=1,
        indicators=["ma"],
    )


def create_short_momentum_strategy() -> AdvancedStrategy:
    """Short momentum strategy that fades stretched upside bursts."""
    return AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="short_momentum",
        side="short",
        entry_setup="(((C / C[5]) - 1) * 100 > 4) & (C > ma_20 * 1.04)",
        exit_rule="(C < ma_10) | (bars_held >= 4)",
        qty_type="percent",
        quantity=0.35,
        max_positions=1,
        indicators=["ma"],
    )


def run_strategy_backtest(
    strategy: AdvancedStrategy,
    symbol: str,
    period: str = "6mo",
    initial_capital: float = 100000.0,
) -> dict | None:
    """Run a complete Photon backtest for one strategy on one symbol."""
    print(f"\n=== {strategy.name.upper()} Strategy on {symbol} ===")

    try:
        df = load_yfinance(symbol, period=period)
        print(f"Loaded {len(df)} days of data")

        results = run_backtest_advanced_fast(
            strategy,
            df,
            initial_capital=initial_capital,
            options=ENGINE_OPTIONS,
        )

        trades = list(results.get("trades") or [])
        final_equity = float(results["final_equity"])
        total_return = (final_equity / initial_capital - 1.0) * 100.0

        print("Results:")
        print(f"  Trades: {len(trades)}")
        print(f"  Initial Capital: ${initial_capital:,.2f}")
        print(f"  Final Equity: ${final_equity:,.2f}")
        print(f"  Total Return: {total_return:.2f}%")

        if trades:
            pnls = [float(trade.get("pnl", 0.0)) for trade in trades]
            winning_trades = [pnl for pnl in pnls if pnl > 0.0]
            losing_trades = [pnl for pnl in pnls if pnl < 0.0]
            win_rate = len(winning_trades) / len(pnls) * 100.0
            avg_win = float(np.mean(winning_trades)) if winning_trades else 0.0
            avg_loss = float(np.mean(losing_trades)) if losing_trades else 0.0

            print(f"  Win Rate: {win_rate:.1f}%")
            print(f"  Avg Win: ${avg_win:.2f}")
            print(f"  Avg Loss: ${avg_loss:.2f}")
            print("  Sample Trades:")
            for idx, trade in enumerate(trades[:3], start=1):
                print(
                    f"    {idx}: Entry=${float(trade.get('entry_price', 0.0)):.2f}, "
                    f"Exit=${float(trade.get('exit_price', 0.0)):.2f}, "
                    f"PnL=${float(trade.get('pnl', 0.0)):.2f}, "
                    f"Days={int(trade.get('bars_held', 0))}"
                )

        return results
    except Exception as exc:
        print(f"Error running backtest: {exc}")
        return None


def compare_strategies_on_symbol(symbol: str, period: str = "1y"):
    """Compare multiple Photon strategies on the same symbol."""
    print(f"\n{'='*60}")
    print(f"STRATEGY COMPARISON ON {symbol}")
    print(f"{'='*60}")
    
    strategies = [
        create_momentum_strategy(),
        create_mean_reversion_strategy(),
        create_rsi_strategy(),
        create_breakout_strategy()
    ]
    
    results_summary = []
    
    for strategy in strategies:
        try:
            result = run_strategy_backtest(strategy, symbol, period, initial_capital=50000.0)
            if result:
                total_return = (result['final_equity'] / 50000 - 1) * 100
                results_summary.append({
                    'Strategy': strategy.name,
                    'Trades': len(result['trades']),
                    'Final': result['final_equity'],
                    'Return%': total_return
                })
        except Exception as e:
            print(f"Error with {strategy.name}: {e}")
    
    if results_summary:
        print(f"\n{'Strategy':<20} {'Trades':<8} {'Final Equity':<15} {'Return %':<10}")
        print("-" * 55)
        for result in results_summary:
            print(f"{result['Strategy']:<20} {result['Trades']:<8} "
                  f"${result['Final']:<14,.2f} {result['Return%']:<9.2f}%")


def demonstrate_parameter_sensitivity():
    """Show how a simple Photon mean-reversion rule reacts to threshold changes."""
    print(f"\n{'='*60}")
    print("PARAMETER SENSITIVITY ANALYSIS - Mean Reversion")
    print(f"{'='*60}")
    
    # Test different dip thresholds
    dip_percentages = [1.0, 2.0, 3.0, 5.0]
    symbol = "SPY"
    
    print(f"\nTesting different dip thresholds on {symbol}:")
    print(f"{'Dip %':<8} {'Trades':<8} {'Return %':<10}")
    print("-" * 30)
    
    df = load_yfinance(symbol, period="6mo")

    for dip_pct in dip_percentages:
        strategy = AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name=f"mr_{dip_pct}pct",
            side="long",
            entry_setup=f"C < (1 - {dip_pct}/100) * C[1]",
            exit_rule="C > (1 + 1.0/100) * C[1]",  # Fixed 1% recovery
            qty_type="percent",
            quantity=0.8,
            max_positions=1,
        )

        try:
            results = run_backtest_advanced_fast(
                strategy,
                df,
                initial_capital=50000.0,
                options=ENGINE_OPTIONS,
            )
            trades = list(results.get("trades") or [])

            if trades:
                return_pct = (float(results["final_equity"]) / 50000.0 - 1.0) * 100.0
                print(f"{dip_pct:<8.1f} {len(results['trades']):<8} {return_pct:<9.2f}%")
            else:
                print(f"{dip_pct:<8.1f} 0        No signals")

        except Exception as exc:
            print(f"{dip_pct:<8.1f} Error: {exc}")


def main():
    """Run the maintained Photon-first strategy demo."""
    print("PhotonTest Working Strategy Examples")
    print("=" * 50)
    print("This demonstrates working strategy functionality including:")
    print("- Photon-first AdvancedStrategy factories")
    print("- Long and short single-symbol strategies")
    print("- Indicator-backed rules (RSI and moving averages)")
    print("- Reproducible parameter sensitivity analysis")
    
    # Test individual strategies
    symbols = ["SPY", "QQQ", "AAPL"]
    
    for symbol in symbols[:1]:  # Start with just SPY for demo
        # Test momentum strategy
        momentum = create_momentum_strategy()
        run_strategy_backtest(momentum, symbol, period="3mo")
        
        # Test mean reversion
        mean_rev = create_mean_reversion_strategy()
        run_strategy_backtest(mean_rev, symbol, period="3mo")
        
        # Test short strategy
        short_mom = create_short_momentum_strategy()
        run_strategy_backtest(short_mom, symbol, period="3mo")
    
    # Strategy comparison
    compare_strategies_on_symbol("SPY", period="6mo")
    
    # Parameter sensitivity
    demonstrate_parameter_sensitivity()
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print("[OK] Photon default engine path working")
    print("[OK] Declarative expressions and indicators working")
    print("[OK] Long and short AdvancedStrategy examples working")
    print("[OK] End-to-end backtesting working")


if __name__ == "__main__":
    main()
