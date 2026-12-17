"""CLI entry point for photontest_agent.

Usage:
    python -m photontest_agent list-datasets
    python -m photontest_agent list-portfolios
    python -m photontest_agent run MomentumDemo demo_etf 2024-01-01 2024-03-01
    python -m photontest_agent validate portfolio.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from .session import AgentSession, AgentSessionConfig
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.domain.settings import format_metric_value
from photontest.result_helpers import zero_trade_guidance


def cmd_list_datasets(args, session: AgentSession):
    datasets = session.list_datasets(args.pattern)
    if not datasets:
        print("No datasets found.")
        return
    for d in datasets:
        print(f"  {d['name']:<40} {d['size_mb']:>8.2f} MB  {d['modified'][:10]}")


def cmd_describe_dataset(args, session: AgentSession):
    info = session.describe_dataset(args.path)
    print(json.dumps(info, indent=2, default=str))


def cmd_list_portfolios(args, session: AgentSession):
    portfolios = session.list_portfolios(include_demos=not args.no_demos)
    for p in portfolios:
        print(f"  {p['name']:<30} {p['strategies']} strategies  {p['description'][:40]}")


def cmd_list_universes(args, session: AgentSession):
    universes = session.list_universes()
    if not universes:
        print("No universes saved.")
        return
    for u in universes:
        print(f"  {u['name']:<30} {u['count']:>5} symbols  {u['description'][:30]}")


def cmd_validate(args, session: AgentSession):
    path = Path(args.portfolio_file)
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    config = PortfolioConfig.from_json(path.read_text())
    result = session.validate_portfolio(config)
    if result["valid"]:
        print("✓ Portfolio is valid")
    else:
        print("✗ Portfolio has errors:")
        for e in result["errors"]:
            print(f"  - {e}")
    if result["warnings"]:
        print("Warnings:")
        for w in result["warnings"]:
            print(f"  - {w}")
    sys.exit(0 if result["valid"] else 1)


def cmd_run(args, session: AgentSession):
    print(f"Running backtest: {args.portfolio_name}")
    print(f"  Data: {args.data_source}")
    print(f"  Period: {args.start_date} to {args.end_date}")
    try:
        result = session.run_backtest_and_wait(
            portfolio_name=args.portfolio_name,
            data_source=args.data_source,
            start_date=args.start_date,
            end_date=args.end_date,
            initial_capital=args.capital,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"\nStatus: {result['status']}")
    if result["status"] == "completed":
        metrics = result["metrics"]
        print(f"\n=== Results ===")
        for key in ["TotalReturnPct", "CAGR", "MaxDD", "Sharpe", "Trades"]:
            if key in metrics:
                val = metrics[key]
                print(f"  {key:<20} {format_metric_value(key, val):>12}")
        guidance = zero_trade_guidance(
            trade_count=int(metrics.get("Trades", 0)),
            entry_signal_matches=result.get("entry_signal_matches"),
        )
        if guidance:
            print(f"\n{guidance}")
    elif result["error"]:
        print(f"Error: {result['error']}")
    sys.exit(0 if result["status"] == "completed" else 1)


def cmd_build_universe(args, session: AgentSession):
    print(f"Building universe from {args.data_source}...")
    result = session.build_universe_from_data(
        data_source=args.data_source,
        start_date=args.start_date,
        end_date=args.end_date,
        score_by=args.score_by,
        top_n=args.top_n,
        min_coverage_pct=args.min_coverage,
    )
    print(f"Selected {len(result['symbols'])} symbols from {result['stats']['total_symbols']} candidates")
    print(f"Symbols: {', '.join(result['symbols'][:20])}{'...' if len(result['symbols']) > 20 else ''}")
    if args.save:
        session.save_universe(args.save, result["symbols"], f"Built from {args.data_source}")
        print(f"Saved as universe: {args.save}")


def main():
    parser = argparse.ArgumentParser(prog="photontest-agent", description="PhotonTest Agent CLI")
    parser.add_argument("--permissions", default="write_safe", choices=["read_only", "write_safe", "destructive"])
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # list-datasets
    p = subparsers.add_parser("list-datasets", help="List available datasets")
    p.add_argument("--pattern", default="*", help="Glob pattern")
    
    # describe-dataset
    p = subparsers.add_parser("describe-dataset", help="Describe a dataset")
    p.add_argument("path", help="Path to dataset")
    
    # list-portfolios
    p = subparsers.add_parser("list-portfolios", help="List portfolios")
    p.add_argument("--no-demos", action="store_true", help="Exclude demo portfolios")
    
    # list-universes
    p = subparsers.add_parser("list-universes", help="List saved universes")
    
    # validate
    p = subparsers.add_parser("validate", help="Validate a portfolio config file")
    p.add_argument("portfolio_file", help="Path to portfolio JSON file")
    
    # run
    p = subparsers.add_parser("run", help="Run a backtest")
    p.add_argument("portfolio_name", help="Portfolio name")
    p.add_argument("data_source", help="Data source path or identifier")
    p.add_argument("start_date", help="Start date YYYY-MM-DD")
    p.add_argument("end_date", help="End date YYYY-MM-DD")
    p.add_argument("--capital", type=float, default=None, help="Initial capital (default: the portfolio's own)")
    
    # build-universe
    p = subparsers.add_parser("build-universe", help="Build a universe from data")
    p.add_argument("data_source", help="Path to dataset")
    p.add_argument("start_date", help="Start date YYYY-MM-DD")
    p.add_argument("end_date", help="End date YYYY-MM-DD")
    p.add_argument("--score-by", default="avg_dollar_volume", choices=["avg_dollar_volume", "avg_volume", "coverage"])
    p.add_argument("--top-n", type=int, default=50, help="Number of symbols to select")
    p.add_argument("--min-coverage", type=float, default=0.8, help="Minimum coverage percentage")
    p.add_argument("--save", help="Save universe with this name")
    
    args = parser.parse_args()
    session = AgentSession(AgentSessionConfig(permissions=args.permissions))
    
    handlers = {
        "list-datasets": cmd_list_datasets,
        "describe-dataset": cmd_describe_dataset,
        "list-portfolios": cmd_list_portfolios,
        "list-universes": cmd_list_universes,
        "validate": cmd_validate,
        "run": cmd_run,
        "build-universe": cmd_build_universe,
    }
    handlers[args.command](args, session)


if __name__ == "__main__":
    main()
