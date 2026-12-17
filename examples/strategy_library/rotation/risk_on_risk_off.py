"""Risk-On / Defensive Rotation Example.

Idea: Switch between a risk-on SPY sleeve and a defensive TLT fallback sleeve.
Mechanism: Rebalance monthly; hold SPY above its 200-day moving average and
use TLT when the risk-on sleeve is empty.
Knobs: The symbols, moving-average length, and monthly cadence are explicit in
the two strategy factories below.
Not: A market-timing edge claim, a volatility target, or a production risk
model.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy

# Risk-on = SPY, fallback sleeve = TLT.
SYMBOLS = ["SPY", "TLT"]

def create_strategies() -> list["AdvancedStrategy"]:
    """Create risk-on/risk-off switching strategies."""
    from photontest.advanced_strategy import AdvancedStrategy
    # Risk-on: Long SPY when medium-term momentum is positive.
    risk_on = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="RiskOn_SPY",
        side="long",
        entry_setup="(EndOfMonth == 1) & (C > ma_200)",
        exit_rule="(EndOfMonth == 1) & (C < ma_200)",
        setup_score="(C / ma_200) - 1",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,  # Full allocation
        indicators=["ma"],
    )
    risk_on.symbols = ["SPY"]
    # Fallback sleeve: when the SPY sleeve is flat on rebalance day, allocate to TLT.
    risk_off = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="RiskOff_TLT",
        side="long",
        entry_setup="Extern(@RiskOn_SPY, Shares = 0) & (EndOfMonth == 1)",
        exit_rule="EndOfMonth == 1",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )
    risk_off.symbols = ["TLT"]
    return [risk_on, risk_off]

# GUI Preset configuration
PORTFOLIO_CONFIG = {
    "name": "RiskOnRiskOffMomentumSwitch",
        "description": "Switch between SPY and a defensive TLT fallback sleeve based on a monthly 200-day trend filter",
    "strategies": [
        {"slippage": "0.0001 * fill_price", "name": "RiskOn_SPY", "side": "long",
         "symbols": ["SPY"],
            "entry_setup": "(EndOfMonth == 1) & (C > ma_200)", 
            "exit_rule": "(EndOfMonth == 1) & (C < ma_200)",
            "setup_score": "(C / ma_200) - 1", "max_positions": 1,
            "qty_type": "percent", "quantity": 1.0, "indicators": ["ma"]},
           {"slippage": "0.0001 * fill_price", "name": "RiskOff_TLT", "side": "long",
            "symbols": ["TLT"],
         "entry_setup": "Extern(@RiskOn_SPY, Shares = 0) & (EndOfMonth == 1)",
         "exit_rule": "EndOfMonth == 1",
         "setup_score": "1", "max_positions": 1,
         "qty_type": "percent", "quantity": 1.0},
    ],
        "data_source": "yfinance:SPY,TLT",
    "start_date": "2015-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000.0,
    "engine_options": {"engine": "advanced_fast", "allocator_mode": "fast", "shared_cash": True},
}

if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_yfinance_data, print_named_results
    ensure_repo_root_on_path()
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    print("Loading data...")
    data = load_yfinance_data(SYMBOLS, start="2015-01-01", end="2024-01-01")
    print(f"Loaded {len(data)} rows")
    
    strategies = create_strategies()
    print(f"Running {len(strategies)} strategies...")
    
    results = run_backtest_advanced_fast(
        strategies, data,
        initial_capital=100000,
        options={"allocator_mode": "fast", "shared_cash": True, "return_portfolio": True}
    )
    
    print_named_results(results, strategies, "RiskOnRiskOff")

