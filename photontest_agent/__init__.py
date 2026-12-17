# SPDX-License-Identifier: MIT
"""PhotonTest Agent - headless API for agentic backtest workflows.

This package exposes all GUI-equivalent capabilities for programmatic/MCP use.
"""
from .session import AgentSession, AgentSessionConfig
from .workflow import develop_strategy, StrategyDevelopmentWorkflow, StrategyDevResult
from .tools import (
    # Data tools
    list_datasets,
    describe_dataset,
    preview_dataset,
    # Portfolio tools
    list_portfolios,
    get_portfolio,
    save_portfolio,
    validate_portfolio,
    # Universe tools
    list_universes,
    get_universe,
    save_universe,
    delete_universe,
    resolve_universe,
    build_universe_from_data,
    # Run tools
    start_run,
    get_run_status,
    wait_for_run,
    get_run_result,
    get_run_metrics,
    get_run_logs,
    list_runs,
    run_backtest_and_wait,
    # Session management
    get_session,
    reset_session,
)

__all__ = [
    "AgentSession",
    "AgentSessionConfig",
    # Data
    "list_datasets",
    "describe_dataset",
    "preview_dataset",
    # Portfolio
    "list_portfolios",
    "get_portfolio",
    "save_portfolio",
    "validate_portfolio",
    # Universe
    "list_universes",
    "get_universe",
    "save_universe",
    "delete_universe",
    "resolve_universe",
    "build_universe_from_data",
    # Run
    "start_run",
    "get_run_status",
    "wait_for_run",
    "get_run_result",
    "get_run_metrics",
    "get_run_logs",
    "list_runs",
    "run_backtest_and_wait",
    # Session
    "get_session",
    "reset_session",
    # Workflow
    "develop_strategy",
    "StrategyDevelopmentWorkflow",
    "StrategyDevResult",
]

