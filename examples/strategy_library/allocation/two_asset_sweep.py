"""Two Asset Allocation - Sweep Ready.

Idea: Compare fixed stock and bond weights in a two-sleeve portfolio.
Mechanism: Enter both sleeves on the monthly schedule and let the shared-cash
account carry the configured weights.
Knobs: Stock symbol, bond symbol, stock weight, and monthly cadence.
Not: An optimizer, a recommendation of 60/40, or a model of taxes and fees.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

DEFAULT_STOCK = "SPY"
DEFAULT_BOND = "TLT"
DEFAULT_STOCK_WEIGHT = 0.60  # Classic 60/40 allocation

def create_strategies(stock_symbol: str = DEFAULT_STOCK,
                     bond_symbol: str = DEFAULT_BOND,
                     stock_weight: float = DEFAULT_STOCK_WEIGHT) -> list["AdvancedStrategy"]:
    """Create two-asset allocation with specified stock weight."""
    from photontest.advanced_strategy import AdvancedStrategy
    bond_weight = 1.0 - stock_weight
    strategies = []
    if stock_weight > 0:
        stock_strategy = AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name=f"Alloc_{stock_symbol}",
            side="long",
            entry_setup="EndOfMonth == 1",
            exit_rule="EndOfMonth == 1",
            setup_score="1",
            max_positions=1,
            qty_type="percent",
            quantity=stock_weight,
        )
        stock_strategy.symbols = [stock_symbol]
        strategies.append(stock_strategy)
    if bond_weight > 0:
        bond_strategy = AdvancedStrategy(
            slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
            name=f"Alloc_{bond_symbol}",
            side="long",
            entry_setup="EndOfMonth == 1",
            exit_rule="EndOfMonth == 1",
            setup_score="1",
            max_positions=1,
            qty_type="percent",
            quantity=bond_weight,
        )
        bond_strategy.symbols = [bond_symbol]
        strategies.append(bond_strategy)
    return strategies

# GUI Preset configuration (60/40 default)
PORTFOLIO_CONFIG = {
    "name": "TwoAssetAllocationSweep",
    "description": "Classic 60/40 stocks/bonds allocation, ideal for weight sweep experiments",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": "Alloc_SPY", "side": "long",
            "symbols": ["SPY"],
         "entry_setup": "EndOfMonth == 1", "exit_rule": "EndOfMonth == 1",
         "max_positions": 1, "qty_type": "percent", "quantity": 0.60},
        {"slippage": "0.0001 * fill_price", "name": "Alloc_TLT", "side": "long",
            "symbols": ["TLT"],
         "entry_setup": "EndOfMonth == 1", "exit_rule": "EndOfMonth == 1",
         "max_positions": 1, "qty_type": "percent", "quantity": 0.40},
    ],
    "data_source": "yfinance:SPY,TLT",
    "start_date": "2010-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast", "shared_cash": True},
}

# Sweep configuration hints for agent/batch workflows
SWEEP_HINTS = {
    "description": "Sweep stock allocation from 0% to 100%",
    "param_name": "stock_weight",
    "param_range": [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0],
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_named_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading data...")
    data = load_yfinance_data([DEFAULT_STOCK, DEFAULT_BOND], start="2010-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows")
    
    # Run with default 60/40
    strategies = create_strategies()
    print(f"Running 60/40 allocation ({len(strategies)} strategies)...")
    
    results = run_backtest_advanced_fast(
        strategies, data,
        initial_capital=100000,
        options={"allocator_mode": "fast", "shared_cash": True, "return_portfolio": True}
    )
    
    print_named_results(results, strategies, "TwoAssetAllocation_60_40")
    
    # Demo: Run a mini sweep
    print("\n--- Mini Parameter Sweep ---")
    for stock_pct in [0.4, 0.6, 0.8]:
        strats = create_strategies(stock_weight=stock_pct)
        res = run_backtest_advanced_fast(
            strats, data, initial_capital=100000,
            options={"allocator_mode": "fast", "shared_cash": True, "return_portfolio": True}
        )
        if not isinstance(res, list):
            cagr = res.get("CAGR", res.get("ROR", 0))
            sharpe = res.get("Sharpe", 0)
            print(f"  {int(stock_pct*100):3d}% stocks: CAGR={cagr:.2%}, Sharpe={sharpe:.2f}")

