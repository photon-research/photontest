"""Rolling-window robustness analysis over a completed backtest result.

Despite the module name, this is **not** walk-forward optimization. It splits one
already-computed equity curve into N windows and reports per-window stability:
consistency ratio, first-half versus second-half degradation, and each window's Sharpe
relative to the full period. Nothing is re-optimized and the engine is not re-run.

The distinction matters and the old naming actively misled a review:

* here: post-hoc stability diagnostic over a finished result;
* ``photondesk...WalkForwardService.run_walk_forward``: re-runs ONE fixed config
  out-of-sample per window;
* ``photontest.research.walk_forward.walk_forward_optimize``: true walk-forward
  optimization, re-optimizing in-sample and applying the winner out-of-sample.

Metric math is canonical (``photontest.metrics.curve_metrics``); this module owns only
the windowing and aggregation. ``max_dd`` keeps its published negative-fraction units.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from datetime import datetime
import numpy as np
from ..domain.models import ResultModel
from .analytics import account_curves
from ...metrics.calculator import calendar_periods_per_year
from ...metrics.curve_metrics import DEFAULT_PERIODS_PER_YEAR, curve_metrics


@dataclass
class WalkForwardWindow:
    """A single walk-forward analysis window."""
    window_id: int
    start_date: str
    end_date: str
    days: int
    # Performance metrics for this window
    pnl: float
    return_pct: float
    sharpe: float
    max_dd: float
    win_rate: float
    n_trades: int
    # Comparison to full period
    vs_full_sharpe: float  # This window's Sharpe / full period Sharpe
    #: Return observations behind ``sharpe``. A short window previously reported
    #: Sharpe ``0``, which reads as "no excess return" rather than "not enough
    #: evidence"; these two fields let a consumer distinguish them. Defaulted, so
    #: existing agent/MCP payload consumers are unaffected.
    n_observations: int = 0
    insufficient_sample: bool = False


@dataclass
class WalkForwardResult:
    """Results from walk-forward analysis."""
    n_windows: int
    windows: List[WalkForwardWindow]
    # Aggregate metrics
    avg_sharpe: float
    min_sharpe: float
    max_sharpe: float
    sharpe_std: float
    consistency_ratio: float  # % of windows with positive return
    worst_window_return: float
    best_window_return: float
    # Degradation metrics
    first_half_sharpe: float
    second_half_sharpe: float
    degradation_pct: float  # (second_half - first_half) / first_half
    # Equity curves by window
    window_equity_curves: List[List[float]]
    window_dates: List[List[str]]
    # Full period reference
    full_period_sharpe: float
    full_period_return: float


def run_walk_forward_analysis(
    result: ResultModel,
    n_windows: int = 4,
    min_trades_per_window: int = 5,
    periods_per_year: int | None = None,
) -> WalkForwardResult:
    """Run walk-forward analysis on existing backtest results.
    
    This splits the backtest period into N windows and analyzes
    performance consistency across time.
    
    Args:
        result: Backtest result model
        n_windows: Number of windows to split into (default 4 = quarterly for 1 year)
        min_trades_per_window: Minimum trades needed for valid window analysis
    """
    dollars, equity = account_curves(result)
    try:
        dates = list(result.equity_dates or [])
        trades = result.trades or []
    except Exception:
        return _empty_wf_result(n_windows)
    ends = session_ends(result)
    dollars, equity = [dollars[i] for i in ends], [equity[i] for i in ends]
    dates = [dates[i] for i in ends]
    if len(equity) < 50 or len(dates) < 50:
        return _empty_wf_result(n_windows)
    
    # The money before the first bar opens the first window and the whole run, when the run kept it.
    saved = (result.portfolio_metrics or {}).get("Initial Capital")
    opening = [] if saved is None else [float(saved)]
    dollar_marks, marks = [*opening, *dollars], [*opening, *equity]
    
    # Calculate full period metrics
    full_return = (marks[-1] / marks[0] - 1) if marks[0] > 0 else 0
    basis = _resolve_periods_per_year(result, periods_per_year, dates)
    full_sharpe = curve_metrics(marks, periods_per_year=basis).sharpe
    
    # Split into windows
    window_size = len(dates) // n_windows
    windows = []
    window_equity_curves = []
    window_dates_list = []
    
    for i in range(n_windows):
        start_idx = i * window_size
        end_idx = (i + 1) * window_size if i < n_windows - 1 else len(dates)
        
        window_dates = dates[start_idx:end_idx]
        window_equity = equity[start_idx:end_idx]
        
        if len(window_equity) < 2:
            continue
        
        # Normalize equity to start at initial value
        initial = window_equity[0] if window_equity[0] > 0 else equity[0]
        normalized_equity = [initial]
        for j in range(1, len(window_equity)):
            change = dollars[start_idx + j] - dollars[start_idx + j - 1]
            normalized_equity.append(normalized_equity[-1] + change)
        
        window_equity_curves.append(normalized_equity)
        window_dates_list.append(window_dates)
        
        # Calculate window metrics from the previous window's last mark, so the move
        # between two windows counts once and window P&L sums to the full P&L.
        first_mark, end_mark = max(start_idx + len(opening) - 1, 0), end_idx + len(opening)
        metric_equity = marks[first_mark:end_mark]
        window_pnl = dollar_marks[end_mark - 1] - dollar_marks[first_mark]
        window_return = (metric_equity[-1] / metric_equity[0] - 1) if metric_equity[0] > 0 else 0
        window_metrics = curve_metrics(metric_equity, periods_per_year=basis)
        window_sharpe = window_metrics.sharpe
        # Preserve this function's published units (negative fraction) while using the
        # canonical drawdown construction.
        window_max_dd = window_metrics.max_dd_signed_fraction
        
        # Count trades entering in this window: engine trades by entry-bar index,
        # date-string trades by date.
        first_bar = ends[start_idx - 1] + 1 if start_idx else 0
        last_bar = ends[end_idx - 1]
        window_trades = []
        for t in trades:
            entry_bar = _entry_bar(t)
            if entry_bar is not None:
                inside = first_bar <= entry_bar <= last_bar
            else:
                entry_date = str(t.get("entry_date") or t.get("EntryDate", ""))[:10]
                inside = str(window_dates[0])[:10] <= entry_date <= str(window_dates[-1])[:10]
            if inside:
                window_trades.append(t)
        
        n_trades = len(window_trades)
        winners = sum(1 for t in window_trades if (t.get("pnl", 0) or t.get("PnL", 0)) > 0)
        win_rate = winners / n_trades if n_trades > 0 else 0
        
        vs_full = window_sharpe / full_sharpe if full_sharpe != 0 else 0
        
        windows.append(WalkForwardWindow(
            window_id=i + 1,
            start_date=window_dates[0] if window_dates else "",
            end_date=window_dates[-1] if window_dates else "",
            days=len(window_dates),
            pnl=window_pnl,
            return_pct=window_return * 100,
            sharpe=window_sharpe,
            max_dd=window_max_dd * 100,
            win_rate=win_rate,
            n_trades=n_trades,
            vs_full_sharpe=vs_full,
            n_observations=window_metrics.n_observations,
            insufficient_sample=window_metrics.insufficient_sample,
        ))
    
    if not windows:
        return _empty_wf_result(n_windows)
    
    try:
        # Aggregate metrics
        sharpes = [w.sharpe for w in windows]
        returns = [w.return_pct for w in windows]
        
        avg_sharpe = float(np.mean(sharpes)) if sharpes else 0
        min_sharpe = float(np.min(sharpes)) if sharpes else 0
        max_sharpe = float(np.max(sharpes)) if sharpes else 0
        sharpe_std = float(np.std(sharpes)) if len(sharpes) > 1 else 0
        consistency_ratio = sum(1 for r in returns if r > 0) / len(returns) if returns else 0
        
        # First half vs second half degradation
        mid = len(windows) // 2
        first_half_sharpes = [w.sharpe for w in windows[:mid]]
        second_half_sharpes = [w.sharpe for w in windows[mid:]]
        
        first_half_sharpe = float(np.mean(first_half_sharpes)) if first_half_sharpes else 0
        second_half_sharpe = float(np.mean(second_half_sharpes)) if second_half_sharpes else 0
        degradation_pct = ((second_half_sharpe - first_half_sharpe) / abs(first_half_sharpe) * 100) if first_half_sharpe != 0 else 0
    except Exception:
        return _empty_wf_result(n_windows)
    
    return WalkForwardResult(
        n_windows=len(windows),
        windows=windows,
        avg_sharpe=avg_sharpe,
        min_sharpe=min_sharpe,
        max_sharpe=max_sharpe,
        sharpe_std=sharpe_std,
        consistency_ratio=consistency_ratio,
        worst_window_return=float(np.min(returns)),
        best_window_return=float(np.max(returns)),
        first_half_sharpe=first_half_sharpe,
        second_half_sharpe=second_half_sharpe,
        degradation_pct=degradation_pct,
        window_equity_curves=window_equity_curves,
        window_dates=window_dates_list,
        full_period_sharpe=full_sharpe,
        full_period_return=full_return * 100,
    )


def _entry_bar(trade: dict) -> int | None:
    """The engine's integer entry-bar index into ``equity_dates``, when the trade has one."""
    for key in ("entry_date_idx", "entry_date"):
        value = trade.get(key)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
    return None


def session_ends(result: ResultModel) -> list[int]:
    """Bar index behind each daily observation. An intraday result is measured on its
    economic sessions, each valued at its last bar, as the engine's metrics are."""
    equity, dates = result.equity_curves.get("Combined", []), result.equity_dates or []
    if not (getattr(result, "temporal_contract", None) or {}).get("is_intraday"):
        return list(range(min(len(equity), len(dates))))
    labels = result.session_labels
    if labels is None or not len(labels) == len(equity) == len(dates):
        raise ValueError("an intraday run needs bar-aligned session_labels to be measured day by day")
    return [i for i in range(len(labels)) if i + 1 == len(labels) or labels[i + 1] != labels[i]]


def entry_day(trade: dict, dates) -> str:
    """The trade's entry day, YYYY-MM-DD. Engine trades point into ``dates``, the result's ``equity_dates``."""
    bar = _entry_bar(trade)
    return str(trade.get("entry_date") if bar is None else dates[bar])[:10]


def _resolve_periods_per_year(result: ResultModel, override: int | None, dates=None) -> int:
    """Resolve the annualization basis from the result, not from a hardcoded literal.

    Order: explicit override; else 365 when ``dates`` (one per session) trade on weekends;
    else the result's recorded temporal contract, then a basis in its metrics, then the
    daily default.
    """
    if override is not None:
        return int(override)
    contract = getattr(result, "temporal_contract", None) or {}
    metrics = getattr(result, "portfolio_metrics", None) or {}
    declared = next((int(value) for value in (contract.get("trading_days_per_year"),
                                              metrics.get("trading_days_per_year"), metrics.get("periods_per_year"))
                     if isinstance(value, (int, float)) and value > 0), DEFAULT_PERIODS_PER_YEAR)
    return calendar_periods_per_year(dates, declared)


def _empty_wf_result(n_windows: int) -> WalkForwardResult:
    """Return empty result when insufficient data."""
    return WalkForwardResult(
        n_windows=n_windows,
        windows=[],
        avg_sharpe=0,
        min_sharpe=0,
        max_sharpe=0,
        sharpe_std=0,
        consistency_ratio=0,
        worst_window_return=0,
        best_window_return=0,
        first_half_sharpe=0,
        second_half_sharpe=0,
        degradation_pct=0,
        window_equity_curves=[],
        window_dates=[],
        full_period_sharpe=0,
        full_period_return=0,
    )
