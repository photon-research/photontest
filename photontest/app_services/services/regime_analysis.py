"""Market regime detection and performance analysis."""
from __future__ import annotations
from bisect import bisect_left
from dataclasses import dataclass, replace
from enum import Enum
from typing import List, Optional, Dict
from datetime import datetime
import numpy as np
import pandas as pd
from ..domain.models import ResultModel
from .analytics import account_curves, account_trades
from .walk_forward import _resolve_periods_per_year, _entry_bar, entry_day, session_ends


class RegimeType(str, Enum):
    """Market regime classification."""
    BULL = "bull"          # Price above MA, trending up
    BEAR = "bear"          # Price below MA, trending down
    SIDEWAYS = "sideways"  # Low trend strength
    HIGH_VOL = "high_vol"  # Above-average volatility
    LOW_VOL = "low_vol"    # Below-average volatility


@dataclass
class RegimePeriod:
    """A continuous period of a specific regime."""
    regime: RegimeType
    start_date: str
    end_date: str
    days: int
    start_idx: int
    end_idx: int


@dataclass
class RegimePerformance:
    """Strategy performance during a specific regime."""
    regime: RegimeType
    total_days: int
    pct_time: float        # % of backtest in this regime
    pnl: float             # Total P&L during regime
    cagr: float            # Annualized return
    sharpe: float          # Risk-adjusted return
    max_dd: float          # Maximum drawdown (as positive %)
    win_rate: float        # % of winning trades
    n_trades: int          # Number of trades
    contribution_pct: float  # % of total P&L from this regime
    avg_daily_return: float


@dataclass
class RegimeAnalysis:
    """Complete regime analysis result."""
    periods: List[RegimePeriod]
    performance: List[RegimePerformance]
    regime_dates: List[str]          # Date for each bar
    regime_labels: List[RegimeType]  # Regime for each bar
    total_pnl: float
    regime_equity: Dict[str, List[float]]  # Equity curve per regime


def detect_trend_regimes(
    dates: List[str],
    prices: List[float],
    ma_period: int = 200,
    trend_threshold: float = 0.02,
) -> List[RegimePeriod]:
    """Detect bull/bear/sideways regimes based on price vs moving average.

    A day's label comes from the close of the day before: with its own close, a fall would make the day it happens on a bear day.

    Args:
        dates: List of date strings
        prices: List of close prices (benchmark/index)
        ma_period: Moving average period for trend detection
        trend_threshold: % above/below MA to classify as trending
    """
    if len(prices) <= ma_period:
        return []
    
    prices_arr = np.array(prices, dtype=float)
    ma = pd.Series(prices_arr).rolling(ma_period).mean().values
    
    periods = []
    current_regime = None
    period_start_idx = ma_period
    
    for i in range(ma_period, len(prices)):
        if np.isnan(ma[i - 1]) or ma[i - 1] == 0:
            continue
        
        pct_from_ma = (prices_arr[i - 1] - ma[i - 1]) / ma[i - 1]
        
        # Classify regime
        if pct_from_ma > trend_threshold:
            regime = RegimeType.BULL
        elif pct_from_ma < -trend_threshold:
            regime = RegimeType.BEAR
        else:
            regime = RegimeType.SIDEWAYS
        
        # Track regime changes
        if regime != current_regime:
            if current_regime is not None:
                periods.append(RegimePeriod(
                    regime=current_regime,
                    start_date=dates[period_start_idx],
                    end_date=dates[i - 1],
                    days=i - period_start_idx,
                    start_idx=period_start_idx,
                    end_idx=i - 1,
                ))
            current_regime = regime
            period_start_idx = i
    
    # Close final period
    if current_regime is not None:
        periods.append(RegimePeriod(
            regime=current_regime,
            start_date=dates[period_start_idx],
            end_date=dates[-1],
            days=len(prices) - period_start_idx,
            start_idx=period_start_idx,
            end_idx=len(prices) - 1,
        ))
    
    return periods


def detect_volatility_regimes(
    dates: List[str],
    prices: List[float],
    vol_lookback: int = 21,
    vol_ma_period: int = 63,
) -> List[RegimePeriod]:
    """Detect high/low volatility regimes. A day's label comes from the days before it, as in ``detect_trend_regimes``.

    Args:
        dates: List of date strings
        prices: List of close prices
        vol_lookback: Period for calculating rolling volatility
        vol_ma_period: Period for average volatility baseline
    """
    if len(prices) < max(vol_lookback, vol_ma_period) + 10:
        return []
    
    prices_arr = np.array(prices)
    returns = np.diff(prices_arr) / prices_arr[:-1]
    returns = np.nan_to_num(returns, nan=0)
    
    # Calculate rolling volatility
    vol_series = pd.Series(returns).rolling(vol_lookback).std().values
    vol_ma = pd.Series(vol_series).rolling(vol_ma_period).mean().values
    
    periods = []
    current_regime = None
    start_idx = vol_ma_period + vol_lookback + 1
    period_start_idx = start_idx
    
    for i in range(start_idx, len(prices)):
        vol_idx = i - 2  # Returns are offset by 1: the last one known when day i begins
        if vol_idx >= len(vol_series) or np.isnan(vol_ma[vol_idx]) or vol_ma[vol_idx] == 0:
            continue
        
        vol_ratio = vol_series[vol_idx] / vol_ma[vol_idx]
        
        if vol_ratio > 1.2:
            regime = RegimeType.HIGH_VOL
        elif vol_ratio < 0.8:
            regime = RegimeType.LOW_VOL
        else:
            continue  # Skip neutral vol periods
        
        if regime != current_regime:
            if current_regime is not None:
                periods.append(RegimePeriod(
                    regime=current_regime,
                    start_date=dates[period_start_idx],
                    end_date=dates[i - 1],
                    days=i - period_start_idx,
                    start_idx=period_start_idx,
                    end_idx=i - 1,
                ))
            current_regime = regime
            period_start_idx = i
    
    if current_regime is not None:
        periods.append(RegimePeriod(
            regime=current_regime,
            start_date=dates[period_start_idx],
            end_date=dates[-1],
            days=len(prices) - period_start_idx,
            start_idx=period_start_idx,
            end_idx=len(prices) - 1,
        ))
    
    return periods


def get_regime_labels(
    periods: List[RegimePeriod],
    n_dates: int,
) -> List[Optional[RegimeType]]:
    """Convert regime periods to per-date labels."""
    labels = [None] * n_dates
    for period in periods:
        for i in range(period.start_idx, min(period.end_idx + 1, n_dates)):
            labels[i] = period.regime
    return labels


def analyze_regime_performance(
    result: ResultModel,
    periods: List[RegimePeriod],
    dollars: Optional[List[float]] = None,
) -> List[RegimePerformance]:
    """Calculate strategy performance during each regime type.
    
    Args:
        result: Backtest result
        periods: List of regime periods
        dollars: The curve its profits are read from, when the account's own holds deposits or withdrawals
    """
    equity = result.equity_curves.get("Combined", [])
    dollars = equity if dollars is None else dollars
    dates = result.equity_dates
    trades = account_trades(result.trades or [])
    
    if not equity or len(equity) < 2:
        return []
    
    # Group periods by regime type
    regime_periods: Dict[RegimeType, List[RegimePeriod]] = {}
    for p in periods:
        if p.regime not in regime_periods:
            regime_periods[p.regime] = []
        regime_periods[p.regime].append(p)
    
    # Calculate total P&L for contribution %
    total_pnl = dollars[-1] - dollars[0]
    periods_per_year = _resolve_periods_per_year(result, None, dates)
    
    performances = []
    
    for regime_type, regime_ps in regime_periods.items():
        total_days = sum(p.days for p in regime_ps)
        pct_time = total_days / len(dates) if dates else 0
        
        # Each day counts from the previous close, so the regimes add up to the account
        regime_pnl = 0
        regime_returns = []
        
        for p in regime_ps:
            start_idx = max(p.start_idx - 1, 0)
            end_idx = min(p.end_idx, len(equity) - 1)
            
            if start_idx < end_idx:
                period_pnl = dollars[end_idx] - dollars[start_idx]
                regime_pnl += period_pnl
                
                # Daily returns in this period
                for i in range(start_idx + 1, end_idx + 1):
                    if equity[i - 1] > 0:
                        regime_returns.append((equity[i] - equity[i - 1]) / equity[i - 1])
        
        # Calculate metrics
        regime_returns_arr = np.array(regime_returns) if regime_returns else np.array([0])
        avg_daily = float(np.mean(regime_returns_arr)) if len(regime_returns_arr) > 0 else 0
        
        # Annualized return
        cagr = avg_daily * periods_per_year if avg_daily else 0
        
        # Sharpe
        std_daily = float(np.std(regime_returns_arr)) if len(regime_returns_arr) > 1 else 0
        sharpe = (avg_daily * np.sqrt(periods_per_year)) / std_daily if std_daily > 0 else 0
        
        # Max drawdown during regime
        max_dd = 0
        for p in regime_ps:
            start_idx = max(p.start_idx - 1, 0)
            end_idx = min(p.end_idx, len(equity) - 1)
            if start_idx < end_idx:
                period_equity = equity[start_idx:end_idx + 1]
                running_max = np.maximum.accumulate(period_equity)
                dd = (np.array(period_equity) - running_max) / running_max
                dd = np.nan_to_num(dd, nan=0)
                max_dd = min(max_dd, float(np.min(dd)))
        
        # Trades during regime
        regime_trades = []
        for t in trades:
            day = entry_day(t, dates)
            if any(p.start_date[:10] <= day <= p.end_date[:10] for p in regime_ps):
                regime_trades.append(t)
        
        n_trades = len(regime_trades)
        winners = sum(1 for t in regime_trades if (t.get("pnl", 0) or t.get("PnL", 0)) > 0)
        win_rate = winners / n_trades if n_trades > 0 else 0
        
        # Contribution %
        contribution = (regime_pnl / abs(total_pnl) * 100) if total_pnl != 0 else 0
        
        performances.append(RegimePerformance(
            regime=regime_type,
            total_days=total_days,
            pct_time=pct_time,
            pnl=regime_pnl,
            cagr=cagr,
            sharpe=sharpe,
            max_dd=abs(max_dd) * 100,
            win_rate=win_rate,
            n_trades=n_trades,
            contribution_pct=contribution,
            avg_daily_return=avg_daily,
        ))
    
    # Sort by P&L contribution
    performances.sort(key=lambda x: x.contribution_pct, reverse=True)
    
    return performances


def run_regime_analysis(
    result: ResultModel,
    benchmark_prices: Optional[List[float]] = None,
    ma_period: int = 50,
    trend_threshold: float = 0.03,
) -> RegimeAnalysis:
    """Run complete regime analysis on backtest results. Each day belongs to the regime of the benchmark's close the day before.

    Args:
        result: Backtest result model
        benchmark_prices: Benchmark prices aligned with the result's dates (required)
        ma_period: MA period for trend detection
        trend_threshold: % threshold for bull/bear classification
    """
    if not benchmark_prices:
        # The strategy's own equity would label its own good and bad stretches as regimes.
        raise ValueError("regime analysis needs benchmark prices; none were given")
    ends = session_ends(result)  # an intraday run is measured day by day
    dates = [result.equity_dates[i] for i in ends]
    dollars, equity = ([curve[i] for i in ends] for curve in account_curves(result))
    prices = [benchmark_prices[i] for i in ends]
    trades = [t if (bar := _entry_bar(t)) is None else {**t, "entry_date_idx": bisect_left(ends, bar)}
              for t in result.trades or []]
    result = replace(result, equity_dates=dates, equity_curves={"Combined": equity}, trades=trades)
    if np.isfinite(np.array(prices, dtype=float)).sum() < ma_period:
        raise ValueError(f"regime analysis needs at least {ma_period} days with a benchmark price")
    
    # Detect trend regimes
    periods = detect_trend_regimes(dates, prices, ma_period, trend_threshold)
    
    # Get per-date regime labels
    regime_labels = get_regime_labels(periods, len(dates))
    
    # Analyze performance by regime
    performance = analyze_regime_performance(result, periods, dollars)
    
    # Build regime equity curves
    regime_equity = {}
    for regime_type in RegimeType:
        regime_eq = []
        cumulative = dollars[0] if dollars else 0
        for i, (eq_val, label) in enumerate(zip(dollars, regime_labels)):
            if i == 0:
                regime_eq.append(cumulative)
            else:
                if label == regime_type:
                    daily_change = eq_val - dollars[i - 1]
                    cumulative += daily_change
                regime_eq.append(cumulative)
        if sum(1 for l in regime_labels if l == regime_type) > 0:
            regime_equity[regime_type.value] = regime_eq
    
    total_pnl = dollars[-1] - dollars[0] if dollars else 0
    
    return RegimeAnalysis(
        periods=periods,
        performance=performance,
        regime_dates=dates,
        regime_labels=regime_labels,
        total_pnl=total_pnl,
        regime_equity=regime_equity,
    )
