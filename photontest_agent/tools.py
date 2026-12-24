"""Standalone tool functions for MCP/CLI use.

These wrap AgentSession methods for stateless invocation.
A shared session is used for convenience; reset with reset_session().
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional
from photontest.app_services.domain.portfolio_config import PortfolioConfig

from .session import AgentSession, AgentSessionConfig

# Module-level session (lazy init)
_session: Optional[AgentSession] = None

def get_session() -> AgentSession:
    """Get or create the shared session."""
    global _session
    if _session is None:
        _session = AgentSession()
    return _session

def reset_session(config: Optional[AgentSessionConfig] = None) -> AgentSession:
    """Reset the shared session (for testing or new conversations)."""
    global _session
    _session = AgentSession(config)
    return _session

# --- Data tools ---
def list_datasets(pattern: str = "*") -> List[Dict[str, Any]]:
    """List available datasets."""
    return get_session().list_datasets(pattern)

def describe_dataset(path: str) -> Dict[str, Any]:
    """Get schema/stats for a dataset."""
    return get_session().describe_dataset(path)

def preview_dataset(path: str, rows: int = 10) -> List[Dict[str, Any]]:
    """Preview first N rows of a dataset."""
    return get_session().preview_dataset(path, rows)


# --- Expression help tools ---
def get_expression_reference(include_patterns: bool = True, mode: str = "full") -> Dict[str, Any]:
    """Get a structured reference of supported expression functions/identifiers."""
    return get_session().get_expression_reference(include_patterns=include_patterns, mode=mode)

# --- Portfolio tools ---
def list_portfolios(include_demos: bool = True) -> List[Dict[str, Any]]:
    """List available portfolios."""
    return get_session().list_portfolios(include_demos)

def get_portfolio(name: str) -> Optional[PortfolioConfig]:
    """Get a portfolio by name."""
    return get_session().get_portfolio(name)

def save_portfolio(config: PortfolioConfig) -> str:
    """Save a portfolio. Returns path."""
    return get_session().save_portfolio(config)

def validate_portfolio(config: PortfolioConfig) -> Dict[str, Any]:
    """Validate a portfolio config."""
    return get_session().validate_portfolio(config)

# --- Universe tools ---
def list_universes() -> List[Dict[str, Any]]:
    """List all saved symbol universes."""
    return get_session().list_universes()

def get_universe(name: str) -> Optional[Dict[str, Any]]:
    """Get a universe by name."""
    return get_session().get_universe(name)

def save_universe(name: str, symbols: List[str], description: str = "") -> None:
    """Save a symbol universe."""
    return get_session().save_universe(name, symbols, description)

def delete_universe(name: str) -> bool:
    """Delete a universe."""
    return get_session().delete_universe(name)

def resolve_universe(name: str) -> List[str]:
    """Resolve a universe name to a list of symbols."""
    return get_session().resolve_universe(name)

def build_universe_from_data(
    data_source: str,
    start_date: str,
    end_date: str,
    score_by: str = "avg_dollar_volume",
    top_n: int = 50,
    min_coverage_pct: float = 0.8,
) -> Dict[str, Any]:
    """Build a dynamic universe from dataset.
    
    Supports CSV files and Binance Vision (binancevision:um or binancevision:spot).
    """
    return get_session().build_universe_from_data(
        data_source, start_date, end_date, score_by, top_n, min_coverage_pct
    )


# --- Binance Vision tools ---
def sync_binancevision_daily(
    market: str = "um",
    start_date: str = None,
    end_date: str = None,
    symbols: Optional[List[str]] = None,
    include_funding_rates: bool = False,
) -> Dict[str, Any]:
    """Sync Binance Vision daily kline data to local cache.
    
    Args:
        market: "um" (USDT-M futures) or "spot"
        start_date: Start date YYYY-MM-DD (default: 1 year ago)
        end_date: End date YYYY-MM-DD (default: yesterday)
        symbols: List of symbols to sync (None = all available)
        include_funding_rates: If True, also sync funding rates (UM only; requires ccxt)
    """
    return get_session().sync_binancevision_daily(market, start_date, end_date, symbols, include_funding_rates=include_funding_rates)


def sync_binancevision_full_history(market: str = "um", symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Sync full history (market genesis → yesterday) for Binance Vision."""
    return get_session().sync_binancevision_full_history(market, symbols)


def list_binancevision_symbols(
    market: str = "um",
    quote_asset: str = "USDT",
) -> Dict[str, Any]:
    """List available symbols from Binance Vision.
    
    Args:
        market: "um" (USDT-M futures) or "spot"
        quote_asset: Quote asset filter (default: "USDT")
    """
    return get_session().list_binancevision_symbols(market, quote_asset)


def describe_binancevision_cache(market: str = "um") -> Dict[str, Any]:
    """Describe the local Binance Vision cache state.
    
    Args:
        market: "um" (USDT-M futures) or "spot"
    """
    return get_session().describe_binancevision_cache(market)


def bootstrap_binancevision_seed(market: str = "um", seed_csv_path: Optional[str] = None) -> Dict[str, Any]:
    """Initialize Binance Vision cache from bundled seed dataset (instant)."""
    return get_session().bootstrap_binancevision_seed(market, seed_csv_path)


def build_bundled_binancevision_parquet(
    market: str = "um",
    top_n: int = 200,
    years: int = 5,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build/update a bundled parquet file in repo `data/` from the local Binance Vision cache."""
    return get_session().build_bundled_binancevision_parquet(market, top_n, years, out_path)


# --- Run tools ---
def start_run(
    portfolio_name: str,
    data_source: str,
    start_date: str,
    end_date: str,
    initial_capital: Optional[float] = None,
    symbols_include: Optional[List[str]] = None,
    symbols_exclude: Optional[List[str]] = None,
    portfolio_config_json: Optional[str] = None,
    engine_options: Optional[Dict[str, Any]] = None,
    benchmark_source: Optional[str] = None,
) -> str:
    """Start a backtest run. Returns run_id."""
    portfolio_config = None
    if portfolio_config_json:
        portfolio_config = PortfolioConfig.from_json(portfolio_config_json)
    if benchmark_source:
        engine_options = dict(engine_options or {})
        engine_options["benchmark_source"] = benchmark_source
    return get_session().start_run(
        portfolio_name, data_source, start_date, end_date,
        initial_capital, symbols_include, symbols_exclude, portfolio_config,
        engine_options=engine_options
    )

def get_run_status(run_id: str) -> Dict[str, Any]:
    """Get status of a run."""
    return get_session().get_run_status(run_id)

def wait_for_run(run_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
    """Wait for a run to complete."""
    return get_session().wait_for_run(run_id, timeout)

def get_run_result(run_id: str) -> Optional[Dict[str, Any]]:
    """Get result for a completed run (as dict)."""
    result = get_session().get_run_result(run_id)
    if result:
        return result.to_dict()
    return None

def get_run_metrics(run_id: str) -> Dict[str, Any]:
    """Get just the metrics for a run."""
    return get_session().get_run_metrics(run_id)

def get_run_logs(run_id: str, limit: int = 500) -> List[str]:
    """Get log lines for a run (tail)."""
    return get_session().get_run_logs(run_id, limit=limit)

def list_runs(limit: int = 20) -> List[Dict[str, Any]]:
    """List recent runs."""
    return get_session().list_runs(limit)

# --- Charts and Reports ---
def generate_equity_chart(run_id: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """Generate equity curve PNG for a run. Returns {path}."""
    return get_session().generate_equity_chart(run_id, output_path)

def generate_html_report(run_id: str, output_path: Optional[str] = None, include_charts: bool = True) -> Dict[str, Any]:
    """Generate HTML report for a run. Returns {path, html}."""
    return get_session().generate_html_report(run_id, output_path, include_charts)

def export_metrics_csv(run_id: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """Export metrics CSV for a run. Returns {path}."""
    return get_session().export_metrics_csv(run_id, output_path)

# --- Analysis tools ---
def run_walk_forward(run_id: str, n_windows: int = 4) -> Dict[str, Any]:
    """Slice a completed run's result into N windows (no re-run, no re-optimization)."""
    return get_session().run_walk_forward(run_id, n_windows)

def run_monte_carlo(run_id: str, n_simulations: int = 1000, seed: Optional[int] = None,
                    method: str = "bootstrap") -> Dict[str, Any]:
    """Run Monte Carlo simulation (bootstrap or shuffle) on a completed run."""
    return get_session().run_monte_carlo(run_id, n_simulations, seed, method)

def run_sensitivity_analysis(run_id: str) -> Dict[str, Any]:
    """Run sensitivity analysis on a completed run."""
    return get_session().run_sensitivity_analysis(run_id)

def run_regime_analysis(run_id: str, benchmark: Optional[str] = None) -> Dict[str, Any]:
    """How a completed run did while the benchmark (a Yahoo symbol) rose, fell or went sideways."""
    return get_session().run_regime_analysis(run_id, benchmark)

def run_parameter_sweep(
    portfolio_name: str,
    data_source: str,
    start_date: str,
    end_date: str,
    param_ranges: Dict[str, List[Any]],
    initial_capital: Optional[float] = None,
) -> Dict[str, Any]:
    """Run parameter sweep - test multiple parameter combinations."""
    return get_session().run_parameter_sweep(
        portfolio_name, data_source, start_date, end_date, 
        param_ranges, initial_capital
    )

def generate_notebook_snippet(run_id: str) -> Dict[str, Any]:
    """Generate Python code snippet for Jupyter notebook analysis."""
    return get_session().generate_notebook_snippet(run_id)

def analyze_trade_patterns(run_id: str) -> Dict[str, Any]:
    """Analyze trade patterns (time, streaks, holding periods)."""
    return get_session().analyze_trade_patterns(run_id)

# --- Convenience ---
def run_backtest_and_wait(
    portfolio_name: str,
    data_source: str,
    start_date: str,
    end_date: str,
    initial_capital: Optional[float] = None,
    symbols_include: Optional[List[str]] = None,
    symbols_exclude: Optional[List[str]] = None,
    portfolio_config_json: Optional[str] = None,
    engine_options: Optional[Dict[str, Any]] = None,
    benchmark_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Run backtest and block until complete."""
    portfolio_config = None
    if portfolio_config_json:
        portfolio_config = PortfolioConfig.from_json(portfolio_config_json)
    if benchmark_source:
        engine_options = dict(engine_options or {})
        engine_options["benchmark_source"] = benchmark_source
    return get_session().run_backtest_and_wait(
        portfolio_name, data_source, start_date, end_date,
        initial_capital, symbols_include, symbols_exclude, portfolio_config,
        engine_options=engine_options
    )

