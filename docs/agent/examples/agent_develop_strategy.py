#!/usr/bin/env python3
"""Strategy development from plain English using LLM.

This example shows how to use the develop_strategy workflow to create
trading strategies from natural language descriptions.

REQUIREMENTS:
- Configure an LLM provider in Settings → AI Agent
- Or set OPENROUTER_API_KEY / OPENAI_API_KEY environment variable
"""
from photontest_agent import develop_strategy

def main():
    print("=== PhotonTest Strategy Development Workflow ===\n")
    
    # Define your trading idea in plain English
    strategy_description = """
    I want a mean reversion strategy that:
    - Buys when RSI drops below 30 (oversold)
    - Also requires price to be below the 20-day moving average
    - Sells when RSI rises above 55 or after holding for 5 days
    - Prefers the most oversold symbols (lowest RSI scores first)
    - Holds maximum 4 positions at once
    - Allocates 20% of capital per position
    """
    
    print(f"Strategy Description:\n{strategy_description}\n")
    print("Running development workflow...\n")
    
    # Track progress
    def on_step(step):
        status_icon = {
            "pending": "⏳",
            "running": "🔄",
            "success": "✅",
            "failed": "❌",
        }.get(step.status, "?")
        print(f"  {status_icon} {step.name}: {step.status}")
        if step.error:
            print(f"     Error: {step.error[:100]}")
    
    # Run the workflow
    result = develop_strategy(
        description=strategy_description,
        data_source="demo_etf",  # Use demo data
        start_date="2023-01-01",
        end_date="2024-06-01",
        initial_capital=100000,
        on_step=on_step,
    )
    
    print(f"\n{'='*50}")
    print(f"Workflow completed after {result.iterations} iterations")
    print(f"Success: {result.success}")
    print(f"Message: {result.final_message}")
    
    if result.success and result.portfolio_config:
        print(f"\n--- Generated Strategy ---")
        config = result.portfolio_config
        print(f"Name: {config.name}")
        for i, strat in enumerate(config.strategies):
            print(f"\nStrategy {i+1}: {strat.name}")
            print(f"  Entry: {strat.entry_setup}")
            print(f"  Exit: {strat.exit_rule}")
            print(f"  Score: {strat.setup_score}")
            print(f"  Max Positions: {strat.max_positions}")
            print(f"  Indicators: {strat.indicators}")
        
        if result.backtest_result and result.backtest_result.get("metrics"):
            metrics = result.backtest_result["metrics"]
            print(f"\n--- Backtest Results ---")
            print(f"  Total Return: {metrics.get('TotalReturnPct', 0):.2f}%")
            print(f"  CAGR: {metrics.get('CAGR', 0):.2%}")
            print(f"  Max Drawdown: {metrics.get('MaxDD', 0):.2%}")
            print(f"  Sharpe: {metrics.get('Sharpe', 0):.2f}")
            print(f"  Trades: {metrics.get('Trades', 0)}")
            print(f"  Win Rate: {metrics.get('PctWins', 0):.1f}%")
        
        # Save the strategy for later use
        print(f"\n--- Strategy JSON ---")
        print(config.to_json())

if __name__ == "__main__":
    main()

