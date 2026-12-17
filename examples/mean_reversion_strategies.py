"""Mean Reversion Strategies - PhotonTest Implementation.

Idea: Teach long and short mean-reversion building blocks in declarative form.
Mechanism: The factories combine oversold or overbought tests with limits,
recovery exits, and time stops.
Knobs: Extension thresholds, limit prices, targets, stops, and holding periods.
Not: A translation authority for every RealTest feature or a return claim.

Reusable RSI recipes live in
examples/strategy_library/mean_reversion/rsi_oversold_long.py and
examples/strategy_library/mean_reversion/rsi_limit_entry.py.
This how-to keeps the distinct open/prior-close extension and long/short limit rules.
Entry limits use the completed signal close and may fill on the next bar,
not at that already-observed close.

"""

import pandas as pd
import numpy as np
from photontest import AdvancedStrategy, load_yfinance, run_backtest_advanced_fast


def create_mr_long_strategy():
    """Create mean reversion long strategy matching RealTest example"""
    return AdvancedStrategy(
        name="mr_long",
        side="long",
        # Entry: Buy when price drops 3% below both the open and prior close.
        entry_setup="(C < 0.97 * O) & (C < 0.97 * C[1])",
        # Exit: Sell on first up day OR after max_hold days
        exit_rule="(C > C[1]) | (bars_held >= 5)",
        # Next-bar entry limit at the completed signal close
        entry_limit="C",
        # Exit at profit target
        exit_limit="fill_price * 1.02",
        qty_type="percent",
        quantity=0.95,
    )


def create_mr_short_strategy():
    """Create mean reversion short strategy matching RealTest example"""
    return AdvancedStrategy(
        name="mr_short", 
        side="short",
        # Entry: Short when price rises 5% above both the open and prior close.
        entry_setup="(C > 1.05 * O) & (C > 1.05 * C[1])",
        # Exit: Cover on first down day OR after max_hold days
        exit_rule="(C < C[1]) | (bars_held >= 5)",
        # Next-bar entry limit at the completed signal close
        entry_limit="C",
        # Exit at profit target
        exit_limit="fill_price * 0.98",
        qty_type="percent",
        quantity=0.95,
    )


def run_strategy_backtest(strategy: AdvancedStrategy, symbol: str, period: str = "1y"):
    """Run a backtest for a given strategy"""
    print(f"\n=== {strategy.name.upper()} Strategy on {symbol} ===")
    
    # Load market data
    df = load_yfinance(symbol, period=period)
    print(f"Loaded {len(df)} days of {symbol} data")
    
    try:
        results = run_backtest_advanced_fast(strategy, df, 100000.0)
        
        # Print results
        print(f"Backtest Results:")
        print(f"  Number of trades: {len(results['trades'])}")
        print(f"  Initial capital: $100,000.00")
        print(f"  Final equity: ${results['final_equity']:,.2f}")

        total_return = (results['final_equity'] / 100000.0 - 1) * 100
        print(f"  Total return: {total_return:.2f}%")
        
        if len(results['trades']) > 0:
            # Calculate trade statistics
            pnls = [trade['pnl'] for trade in results['trades']]
            avg_pnl = np.mean(pnls)
            win_rate = len([p for p in pnls if p > 0]) / len(pnls) * 100
            
            print(f"  Average PnL per trade: ${avg_pnl:.2f}")
            print(f"  Win rate: {win_rate:.1f}%")
            
            # Print first few trades
            print(f"  Sample trades:")
            for i, trade in enumerate(results['trades'][:3]):
                print(f"    Trade {i+1}: Entry={trade['entry_price']:.2f}, Exit={trade['exit_price']:.2f}, "
                      f"PnL=${trade['pnl']:.2f}, Held={trade['bars_held']} days")
        
        return results
        
    except Exception as e:
        print(f"Error running strategy: {e}")
        return None


def demonstrate_strategy_variations():
    """Show how to create strategy variations with different parameters"""
    print("\n=== Strategy Parameter Variations ===")
    
    # Conservative version
    conservative = AdvancedStrategy(
        name="mr_long_conservative",
        side="long",
        entry_setup="C < (1 - 3/100) * min_oc_1",  # Only 3% dip
        exit_rule="(C > C[1]) | (bars_held >= 3)",   # Exit faster
        qty_type="percent",
        quantity=0.95,
        parameters={'threshold': 3.0, 'max_hold': 3}
    )
    
    # Aggressive version
    aggressive = AdvancedStrategy(
        name="mr_long_aggressive", 
        side="long",
        entry_setup="C < (1 - 8/100) * min_oc_1",   # Wait for 8% dip
        exit_rule="(C > C[1]) | (bars_held >= 10)",  # Hold longer
        qty_type="percent",
        quantity=0.95,
        parameters={'threshold': 8.0, 'max_hold': 10}
    )
    
    print("Conservative: 3% dip threshold, 3-day max hold")
    print("Aggressive: 8% dip threshold, 10-day max hold")
    
    return conservative, aggressive


def compare_strategies_on_symbol(symbol: str, period: str = "6mo"):
    """Compare different strategy variations on the same symbol"""
    print(f"\n=== Strategy Comparison on {symbol} ===")
    
    strategies = [
        create_mr_long_strategy(),
        create_mr_short_strategy()
    ]
    
    results_summary = []
    
    for strategy in strategies:
        try:
            df = load_yfinance(symbol, period=period)
            results = run_backtest_advanced_fast(strategy, df, 50000.0)

            total_return = (results['final_equity'] / 50000.0 - 1) * 100
            
            results_summary.append({
                'strategy': strategy.name,
                'side': strategy.side,
                'trades': len(results['trades']),
                'final_equity': results['final_equity'],
                'return_pct': total_return
            })
            
        except Exception as e:
            print(f"Error with {strategy.name}: {e}")
    
    # Print comparison table
    print(f"\n{'Strategy':<20} {'Side':<6} {'Trades':<8} {'Final Equity':<15} {'Return %':<10}")
    print("-" * 65)
    for result in results_summary:
        print(f"{result['strategy']:<20} {result['side']:<6} {result['trades']:<8} "
              f"${result['final_equity']:<14,.2f} {result['return_pct']:<9.2f}%")


if __name__ == "__main__":
    print("PhotonTest Mean Reversion Strategies")
    print("=" * 50)
    
    # Test individual strategies
    mr_long = create_mr_long_strategy()
    mr_short = create_mr_short_strategy()
    
    # Run backtests on different symbols
    symbols = ["SPY", "QQQ", "AAPL"]
    
    for symbol in symbols:
        try:
            # Test long strategy
            run_strategy_backtest(mr_long, symbol, period="6mo")
            
            # Test short strategy
            run_strategy_backtest(mr_short, symbol, period="6mo")
            
        except Exception as e:
            print(f"Error testing {symbol}: {e}")
    
    # Compare strategies
    compare_strategies_on_symbol("SPY", period="1y")
    
    print("\n" + "=" * 50)
    print("Mean reversion strategy examples completed!")
    print("Note: These strategies may not be profitable in all market conditions.")
    print("The 2021 meme stock phenomenon particularly hurt mean reversion shorts.")
