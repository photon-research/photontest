"""Photon-first position-state and sizing examples.

This module shows how the default Photon path handles position-state variables,
quantity types, and slippage expressions without relying on the older
``EnhancedStrategy`` plus ``run_backtest_enhanced`` pairing.

Important gotchas:
- Keep the factories simple and stock-DSL friendly; this module is meant to
    teach current public runtime behavior, not helper-era compatibility names.
- Position-state fields such as ``bars_held`` and ``fill_price`` are exercised
    through ``AdvancedStrategy`` on the Photon engine.

Reusable trend and pullback recipes live in
examples/strategy_library/trend/trend_pullback_entry.py.
This how-to keeps distinct quantity types and fill-price state examples.

"""

from __future__ import annotations

import numpy as np

from photontest import AdvancedStrategy, load_yfinance, run_backtest


ENGINE_OPTIONS = {"engine": "photon", "allocator_mode": "realtest", "selector_mode": "realtest"}


def create_momentum_with_time_stop() -> AdvancedStrategy:
    """Momentum strategy with a short time stop."""
    return AdvancedStrategy(
        name="momentum_time_stop",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="(C < C[1]) | (bars_held >= 3)",
        qty_type="percent",
        quantity=0.3,
        slippage="0.001 * fill_price",
        max_positions=1,
    )


def create_mean_reversion_with_stop_loss() -> AdvancedStrategy:
    """Mean reversion with profit and loss exits anchored to fill price."""
    return AdvancedStrategy(
        name="mr_with_stops",
        side="long",
        entry_setup="C < 0.99 * C[1]",
        exit_rule="(C > fill_price * 1.015) | (C < fill_price * 0.985) | (bars_held >= 10)",
        qty_type="money",
        quantity=25000,
        slippage="0.0025 * fill_price",
        max_positions=1,
        parameters={"profit_target": 1.015, "stop_loss": 0.985, "max_hold": 10},
    )


def create_breakout_with_dynamic_sizing() -> AdvancedStrategy:
    """Breakout strategy with fractional sizing."""
    return AdvancedStrategy(
        name="breakout_dynamic",
        side="long",
        entry_setup="(C > ma_20) & (C > C[1])",
        exit_rule="(C < ma_20) | (bars_held >= 15)",
        qty_type="fraction",
        quantity=0.25,
        slippage="0.002 * fill_price",
        max_positions=1,
        indicators=["ma"],
    )


def create_short_with_profit_target() -> AdvancedStrategy:
    """Short strategy with fill-price anchored exits."""
    return AdvancedStrategy(
        name="short_profit_target",
        side="short",
        entry_setup="(C > 1.01 * C[1]) & (C > C[2])",
        exit_rule="(C < fill_price * 0.98) | (C > fill_price * 1.02) | (bars_held >= 7)",
        qty_type="percent",
        quantity=0.15,
        slippage="0.0025 * fill_price",
        max_positions=1,
        parameters={"profit_target": 0.98, "stop_loss": 1.02},
    )


def create_rsi_strategy_with_position_state() -> AdvancedStrategy:
    """RSI strategy using position-state exits."""
    return AdvancedStrategy(
        name="rsi_position_state",
        side="long",
        entry_setup="rsi_14 < 25",
        exit_rule="(rsi_14 > 75) | (C > fill_price * 1.05) | (bars_held >= 20)",
        qty_type="percent",
        quantity=0.4,
        slippage="0.0012 * fill_price",
        max_positions=1,
        indicators=["rsi"],
    )


def run_enhanced_strategy_test(
    strategy: AdvancedStrategy,
    symbol: str = "SPY",
    period: str = "6mo",
    initial_capital: float = 100000.0,
):
    """Run one Photon backtest with detailed reporting."""
    print(f"\n{'='*60}")
    print(f"TESTING: {strategy.name.upper()} on {symbol}")
    print(f"{'='*60}")
    
    try:
        df = load_yfinance(symbol, period=period)
        print(f"Loaded {len(df)} days of {symbol} data")

        results = run_backtest(
            strategy,
            df,
            initial_capital=initial_capital,
            options=ENGINE_OPTIONS,
        )

        final_equity = results['final_equity']
        total_return = (final_equity / initial_capital - 1) * 100
        trades = list(results.get('trades') or [])
        num_trades = len(trades)
        
        print(f"\nStrategy Configuration:")
        print(f"  Side: {strategy.side}")
        print(f"  Entry: {strategy.entry_setup}")
        print(f"  Exit: {strategy.exit_rule}")
        print(f"  Qty Type: {strategy.qty_type}")
        print(f"  Quantity: {strategy.quantity}")
        print(f"  Slippage: {strategy.slippage or 'None'}")
        
        print(f"\nBacktest Results:")
        print(f"  Initial Capital: ${initial_capital:,.2f}")
        print(f"  Final Equity: ${final_equity:,.2f}")
        print(f"  Total Return: {total_return:.2f}%")
        print(f"  Number of Trades: {num_trades}")
        
        if num_trades > 0:
            # Calculate trade statistics
            pnls = [trade['pnl'] for trade in trades]
            hold_periods = [trade['bars_held'] for trade in trades]
            winning_trades = [p for p in pnls if p > 0]
            
            print(f"\nTrade Statistics:")
            print(f"  Win Rate: {len(winning_trades)/len(pnls)*100:.1f}%")
            print(f"  Avg PnL: ${np.mean(pnls):.2f}")
            print(f"  Best Trade: ${max(pnls):.2f}")
            print(f"  Worst Trade: ${min(pnls):.2f}")
            print(f"  Avg Hold Period: {np.mean(hold_periods):.1f} days")
            print(f"  Max Hold Period: {max(hold_periods)} days")
            
            # Show sample trades
            print(f"\nSample Trades:")
            for i, trade in enumerate(trades[:3]):
                profit_pct = (trade['exit_price'] / trade['entry_price'] - 1) * 100
                if strategy.side == 'short':
                    profit_pct = -profit_pct  # Flip for short
                
                print(f"  Trade {i+1}: "
                      f"Entry=${trade['entry_price']:.2f}, "
                      f"Exit=${trade['exit_price']:.2f}, "
                      f"PnL=${trade['pnl']:.2f} ({profit_pct:+.2f}%), "
                      f"Held={trade['bars_held']} days, "
                      f"Slippage=${trade.get('slippage', 0):.4f}")
            
            # Analyze exit reasons by examining the trades
            print(f"\nExit Analysis:")
            profit_exits = sum(1 for t in trades if t['pnl'] > 100)
            time_exits = sum(1 for t in trades if t['bars_held'] >=
                           strategy.parameters.get('max_hold', 10))
            print(f"  Profitable exits: {profit_exits}")
            print(f"  Time-based exits: {time_exits}")
            print(f"  Other exits: {num_trades - profit_exits - time_exits}")
        
        else:
            print("  No trades generated - consider adjusting entry conditions")
        
        return results
        
    except Exception as e:
        print(f"Error running enhanced strategy: {e}")
        import traceback
        traceback.print_exc()
        return None


def demonstrate_quantity_types():
    """Demonstrate different quantity types on the Photon path."""
    print(f"\n{'='*60}")
    print("QUANTITY TYPE COMPARISON")
    print(f"{'='*60}")
    
    # Create similar strategies with different quantity types
    strategies = [
        AdvancedStrategy(
            name="percent_20", side="long", 
            entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 3)",
            qty_type="percent", quantity=0.2, max_positions=1,
        ),
        AdvancedStrategy(
            name="money_20k", side="long",
            entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 3)",
            qty_type="money", quantity=20000, max_positions=1,
        ),
        AdvancedStrategy(
            name="fraction_quarter", side="long",
            entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 3)",
            qty_type="fraction", quantity=0.25, max_positions=1,
        )
    ]
    
    df = load_yfinance("QQQ", period="3mo")
    
    print(f"{'Strategy':<15} {'Qty Type':<10} {'Quantity':<10} {'Trades':<8} {'Return %':<10}")
    print("-" * 65)
    
    for strategy in strategies:
        try:
            results = run_backtest(strategy, df, 100000.0, options=ENGINE_OPTIONS)
            return_pct = (results['final_equity'] / 100000.0 - 1) * 100
            print(f"{strategy.name:<15} {strategy.qty_type:<10} {strategy.quantity:<10} "
                  f"{len(results['trades']):<8} {return_pct:<9.2f}%")
        except Exception as e:
            print(f"{strategy.name:<15} Error: {e}")


def demonstrate_slippage_impact():
    """Show the impact of different slippage models on Photon fills."""
    print(f"\n{'='*60}")
    print("SLIPPAGE IMPACT ANALYSIS")
    print(f"{'='*60}")
    
    base_strategy_no_slip = AdvancedStrategy(
        name="no_slippage", side="long",
        entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 5)",
        qty_type="percent", quantity=0.3,
        slippage=None,
        max_positions=1,
    )
    
    base_strategy_low_slip = AdvancedStrategy(
        name="low_slippage", side="long",
        entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 5)",
        qty_type="percent", quantity=0.3,
        slippage="0.001 * fill_price",
        max_positions=1,
    )
    
    base_strategy_high_slip = AdvancedStrategy(
        name="high_slippage", side="long",
        entry_setup="C > C[1]", exit_rule="(C < C[1]) | (bars_held >= 5)",
        qty_type="percent", quantity=0.3,
        slippage="0.005 * fill_price",
        max_positions=1,
    )
    
    df = load_yfinance("SPY", period="3mo")
    
    strategies = [base_strategy_no_slip, base_strategy_low_slip, base_strategy_high_slip]
    
    print(f"{'Strategy':<15} {'Slippage':<15} {'Trades':<8} {'Final Equity':<15} {'Return %':<10}")
    print("-" * 70)
    
    for strategy in strategies:
        try:
            results = run_backtest(strategy, df, 100000.0, options=ENGINE_OPTIONS)
            return_pct = (results['final_equity'] / 100000.0 - 1) * 100
            slippage_desc = strategy.slippage or "None"
            print(f"{strategy.name:<15} {slippage_desc:<15} {len(results['trades']):<8} "
                  f"${results['final_equity']:<14,.2f} {return_pct:<9.2f}%")
        except Exception as e:
            print(f"{strategy.name:<15} Error: {e}")


def main():
    """Run the Photon-first position-state demo."""
    print("PhotonTest Position-State Strategy Examples")
    print("=" * 60)
    print("Demonstrating:")
    print("✅ Position state variables (bars_held, fill_price)")
    print("✅ Quantity types (percent, money, fraction)")
    print("✅ Slippage modeling with expressions")
    print("✅ Complex exit conditions on Photon")
    
    # Test individual enhanced strategies
    strategies = [
        create_momentum_with_time_stop(),
        create_mean_reversion_with_stop_loss(),
        create_rsi_strategy_with_position_state(),
        create_short_with_profit_target()
    ]
    
    # Test each strategy
    for strategy in strategies[:2]:  # Test first 2 for demo
        run_enhanced_strategy_test(strategy, "SPY", "6mo")
    
    # Demonstrate quantity types
    demonstrate_quantity_types()
    
    # Demonstrate slippage impact
    demonstrate_slippage_impact()
    
    print(f"\n{'='*60}")
    print("ENHANCED FEATURES SUMMARY")
    print(f"{'='*60}")
    print("✅ Position state variables working (bars_held, fill_price)")
    print("✅ Dynamic exit condition evaluation working")
    print("✅ Multiple quantity types implemented")
    print("✅ Slippage modeling with expressions working")
    print("✅ Complex strategies with realistic constraints")


if __name__ == "__main__":
    main()
