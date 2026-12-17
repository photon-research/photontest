"""Common utilities for strategy-library examples.

Module purpose:
- keep direct-run example entrypoints consistent across daily, intraday, and
  bundled-parquet examples
- centralize repo-relative data resolution so example modules do not each
  reimplement path bootstrap logic
- provide compact result printers for both single-strategy and shared-cash
  portfolio runs

Important gotchas:
- direct-run helpers are intentionally bounded; they support the example
  library's current daily Yahoo path and repo-local parquet files, not every
  production data source
- relative file paths are resolved against the repo root first and then the
  repo `data/` folder so bundled datasets remain GUI-friendly and CLI-friendly
- parquet normalization here assumes the public example contract:
  MultiIndex(date, symbol) or explicit `date` + `symbol` columns
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
FIXTURE_DATA_DIR = REPO_ROOT / "tests" / "fixtures" / "data"


def ensure_repo_root_on_path() -> Path:
    """Insert the repo root into `sys.path` for direct script execution."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return REPO_ROOT


def resolve_repo_file(path_like: str | Path) -> Path:
    """Resolve a file path against common example-library locations.

    Resolution order:
    1. absolute or cwd-relative existing path
    2. repo-root relative path
    3. repo data/ relative path
    4. test fixture data/ relative path
    """
    candidate = Path(path_like).expanduser()
    search_roots = [
        Path.cwd(),
        REPO_ROOT,
        DATA_DIR,
        FIXTURE_DATA_DIR,
        REPO_ROOT / "photontest" / "assets",
    ]

    if candidate.is_absolute() and candidate.exists() and candidate.is_file():
        return candidate.resolve()

    for root in search_roots:
        resolved = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if resolved.exists() and resolved.is_file():
            return resolved

    raise FileNotFoundError(f"Could not resolve example data file: {path_like}")


def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "open": "O",
        "high": "H",
        "low": "L",
        "close": "C",
        "volume": "V",
    }
    return df.rename(columns=rename_map)


def _normalize_multiindex_frame(df: pd.DataFrame) -> pd.DataFrame:
    work = _normalize_ohlcv_columns(df.copy())
    if isinstance(work.index, pd.MultiIndex) and {"date", "symbol"}.issubset(set(work.index.names)):
        return work.sort_index()
    if {"date", "symbol"}.issubset(set(work.columns)):
        tmp = work.copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        return tmp.set_index(["date", "symbol"]).sort_index()
    raise ValueError(
        "Example parquet data must provide MultiIndex(date, symbol) or explicit date+symbol columns"
    )


def load_parquet_data(
    path_like: str | Path,
    *,
    symbols: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Load repo-local parquet data and normalize it to the library contract."""
    resolved = resolve_repo_file(path_like)
    df = _normalize_multiindex_frame(pd.read_parquet(resolved))

    if symbols:
        symbol_set = {str(symbol) for symbol in symbols}
        available = df.index.get_level_values("symbol").astype(str)
        df = df.loc[available.isin(symbol_set)]
    if start or end:
        dates = pd.to_datetime(df.index.get_level_values("date"))
        mask = pd.Series(True, index=df.index)
        if start:
            mask &= dates >= pd.Timestamp(start)
        if end:
            mask &= dates <= pd.Timestamp(end)
        df = df.loc[mask.to_numpy()]
    return df.sort_index()


def load_data_source(
    data_source: str,
    *,
    start: str | None = None,
    end: str | None = None,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    """Load bounded example data from a supported public example source.

    Supported sources:
    - `yfinance:SYM1,SYM2`
    - repo-local `.parquet` paths
    - the bundled deterministic premarket demo
    """
    source = str(data_source).strip()
    if source.startswith("yfinance:"):
        requested = [token.strip() for token in source.replace("yfinance:", "").split(",") if token.strip()]
        final_symbols = symbols or requested
        if not final_symbols:
            raise ValueError("yfinance example sources require at least one symbol")
        return load_yfinance_data(final_symbols, start=start or "2015-01-01", end=end or "2024-01-01")
    if source.lower().endswith((".parquet", ".pq")):
        return load_parquet_data(source, symbols=symbols, start=start, end=end)
    if source == "self_generated_premarket_demo":
        from examples.strategy_library.intraday.selector_first_premarket_gap_and_go import (
            build_demo_data,
        )

        return build_demo_data(symbols=symbols)
    raise ValueError(f"Unsupported example data source: {data_source}")

def load_yfinance_data(
    symbols: list[str],
    start: str = "2015-01-01",
    end: str = "2024-01-01",
) -> pd.DataFrame:
    """Load OHLCV data from Yahoo Finance for multiple symbols.
    
    Returns MultiIndex DataFrame (date, symbol) with columns O, H, L, C, V.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance required: pip install yfinance")
    dfs = []
    for sym in symbols:
        try:
            ticker = yf.Ticker(sym)
            df = ticker.history(start=start, end=end, auto_adjust=False)
            if df.empty:
                print(f"Warning: No data for {sym}")
                continue
            df = df.reset_index()
            df["symbol"] = sym
            df = df.rename(columns={
                "Date": "date", "Open": "O", "High": "H", 
                "Low": "L", "Close": "C", "Volume": "V"
            })
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            dfs.append(df[["date", "symbol", "O", "H", "L", "C", "V"]])
        except Exception as e:
            print(f"Warning: Failed to load {sym}: {e}")
    if not dfs:
        raise ValueError("No data loaded for any symbol")
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.set_index(["date", "symbol"]).sort_index()
    return combined

def print_results(result: dict, name: str = "Strategy"):
    """Print summary of backtest results."""
    from photontest.metrics import calculate_metrics
    calculated = calculate_metrics(result, periods_per_year=252)
    initial_capital = float(result.get("initial_capital", 0.0) or 0.0)
    net_profit = float(calculated.get("NetProfit", 0.0) or 0.0)
    total_return = net_profit / initial_capital if initial_capital else 0.0
    cagr = float(calculated.get("ROR", 0.0) or 0.0)
    max_drawdown = float(calculated.get("MaxDD", 0.0) or 0.0)
    sharpe = float(calculated.get("Sharpe", 0.0) or 0.0)
    win_rate = float(calculated.get("PctWins", 0.0) or 0.0)
    trades = result.get("trades", [])
    equity = result.get("equity_curve", [])
    print(f"\n{'='*50}")
    print(f" {name} Results")
    print(f"{'='*50}")
    print(f" Total Return: {total_return*100:.2f}%")
    print(f" CAGR:         {cagr*100:.2f}%")
    print(f" Max Drawdown: {max_drawdown:.2f}%")
    print(f" Sharpe Ratio: {sharpe:.2f}")
    print(f" Win Rate:     {win_rate*100:.1f}%")
    print(f" Total Trades: {len(trades)}")
    if len(equity):
        print(f" Final Equity: ${equity[-1]:,.0f}")
    print(f"{'='*50}\n")


def print_named_results(results: dict | list[dict], strategies: list, name: str) -> None:
    """Print strategy rows by name and the shared account row when present."""
    if not isinstance(results, list):
        print_results(results, name)
        return

    result_by_name = {row.get("strategy_name"): row for row in results}
    for strategy in strategies:
        row = result_by_name.get(strategy.name)
        if row is None:
            raise RuntimeError(f"Missing result row for strategy {strategy.name!r}")
        print_results(row, strategy.name)

    portfolio = result_by_name.get("PORTFOLIO")
    if portfolio is not None:
        print_results(portfolio, name)


def print_portfolio_results(results: list[dict], name: str = "Portfolio") -> None:
    """Print compact shared-cash portfolio metrics for multi-strategy runs."""
    from photontest.metrics import calculate_portfolio_metrics

    metrics = calculate_portfolio_metrics(
        [row for row in results if row.get("strategy_name") != "PORTFOLIO"],
        periods_per_year=252,
        portfolio_result=next(row for row in results if row.get("strategy_name") == "PORTFOLIO"),
    )
    sharpe = float(metrics.get("Sharpe", 0.0) or 0.0)
    total_return = float(metrics.get("ROR", 0.0) or 0.0)
    max_dd = float(metrics.get("MaxDD", 0.0) or 0.0)
    if abs(total_return) <= 1.0:
        total_return *= 100.0
    if abs(max_dd) <= 1.0:
        max_dd *= 100.0

    print(f"\n{'='*50}")
    print(f" {name} Results")
    print(f"{'='*50}")
    print(f" Total Return: {total_return:.2f}%")
    print(f" Sharpe Ratio: {sharpe:.2f}")
    print(f" Max Drawdown: {max_dd:.2f}%")
    print(f" Strategy Runs: {len(results)}")
    print(f"{'='*50}\n")

def make_portfolio_config(
    name: str,
    description: str,
    strategies: list[dict],
    data_source: str = "yfinance:SPY,TLT",
    start_date: str = "2015-01-01",
    end_date: str = "2024-01-01",
    initial_capital: float = 100000.0,
    engine_options: Optional[dict] = None,
) -> dict:
    """Create a portfolio config dict for GUI preset."""
    return {
        "name": name,
        "description": description,
        "strategies": strategies,
        "data_source": data_source,
        "start_date": start_date,
        "end_date": end_date,
        "initial_capital": initial_capital,
        "engine_options": engine_options or {"engine": "advanced_fast", "allocator_mode": "fast"},
    }







