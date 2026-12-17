#!/usr/bin/env python3
"""Basic usage of the PhotonTest Agent API.

This example shows how to use the AgentSession for programmatic backtesting.
Pass ``--output-dir`` to choose where its session JSON is saved.
"""
import argparse
from pathlib import Path

from photontest_agent import AgentSession, AgentSessionConfig
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

INITIAL_CAPITAL = 100_000.0


def main(output_dir: Path = Path("outputs")) -> int:
    # Create an agent session
    session = AgentSession(AgentSessionConfig(
        permissions="write_safe",  # Can save portfolios/universes
        timeout_seconds=120.0,
    ))
    
    print("=== PhotonTest Agent Basic Usage ===\n")
    
    # 1. List available datasets
    print("Available datasets:")
    for ds in session.list_datasets()[:5]:
        print(f"  - {ds['name']}: {ds['size_mb']:.1f} MB")
    print()
    
    # 2. List available portfolios
    print("Available portfolios:")
    for p in session.list_portfolios():
        print(f"  - {p['name']}: {p['strategies']} strategies")
    print()
    
    # 3. Create and validate a custom strategy
    print("Creating custom strategy...")
    config = PortfolioConfig(
        name="ExampleMomentum",
        description="Example momentum strategy from agent",
        strategies=[StrategyConfig(
            name="SimpleMomentum",
            side="long",
            entry_setup="(C > ma_20) & (roc_5 > 0)",
            exit_rule="(C < ma_10) | (bars_held >= 10)",
            setup_score="roc_5",
            max_positions=5,
            qty_type="percent",
            quantity=0.18,
            indicators=["ma", "roc"],
        )]
    )
    
    validation = session.validate_portfolio(config)
    print(f"Validation: {'✓ Valid' if validation['valid'] else '✗ Invalid'}")
    if validation['errors']:
        print(f"  Errors: {validation['errors']}")
    if validation['warnings']:
        print(f"  Warnings: {validation['warnings']}")
    print()
    
    # 4. Run a backtest with a demo portfolio
    print("Running backtest with MomentumDemo on demo_etf...")
    result = session.run_backtest_and_wait(
        portfolio_name="MomentumDemo",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-06-01",
        initial_capital=INITIAL_CAPITAL,
    )
    
    print(f"Status: {result['status']}")
    if result['status'] == 'completed':
        metrics = result['metrics']
        print(f"Results:")
        total_return_pct = metrics.get('NetProfit', 0) / INITIAL_CAPITAL * 100
        print(f"  Total Return: {total_return_pct:.2f}%")
        print(f"  ROR: {metrics.get('ROR', 0) * 100:.2f}%")
        print(f"  Max Drawdown: {metrics.get('MaxDD', 0):.2f}%")
        print(f"  Sharpe Ratio: {metrics.get('Sharpe', 0):.2f}")
        print(f"  Trades: {metrics.get('Trades', 0)}")
    else:
        print(f"Error: {result.get('error', 'Unknown')}")
    
    # 5. Save session for later
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = session.save(output_dir / "session.json")
    print(f"\nSession saved to: {path}")
    return 0 if result['status'] == 'completed' else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="directory for the saved session (default: ./outputs)",
    )
    return parser.parse_args(argv)

if __name__ == "__main__":
    raise SystemExit(main(output_dir=parse_args().output_dir))
