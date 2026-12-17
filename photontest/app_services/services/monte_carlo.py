"""Monte Carlo simulation and robustness analysis for backtests."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from ..domain.models import ResultModel
from .analytics import account_trades
from .walk_forward import _resolve_periods_per_year


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation."""
    n_simulations: int
    method: str  # "trade_shuffle" or "returns_bootstrap"
    # Final equity distribution
    final_equities: list[float]
    median_final: float
    pct_5: float
    pct_25: float
    pct_75: float
    pct_95: float
    original_final: float
    # Equity bands over time (for plotting)
    equity_pct_5: list[float]
    equity_pct_25: list[float]
    equity_median: list[float]
    equity_pct_75: list[float]
    equity_pct_95: list[float]
    dates: list[str]
    # Robustness metrics
    pct_profitable: float  # % of simulations ending with profit
    pct_beat_original: float  # % of simulations beating original
    prob_of_ruin: float  # % of simulations hitting < threshold (default 50% loss)
    expected_max_dd: float  # Average max drawdown across simulations
    max_dd_pct_95: float  # 95th percentile max drawdown
    # Distribution of key metrics
    sharpe_distribution: Optional[list[float]] = None
    max_dd_distribution: Optional[list[float]] = None


def _adapt_core_result(
    core_result,
    *,
    method: str,
    initial_capital: float,
    original_curve: list[float],
    dates: list[str],
) -> MonteCarloResult:
    final_equities = [
        float(initial_capital) * (1.0 + float(value))
        for value in core_result.final_return_distribution
    ]
    percentile_curves = {
        key: [float(initial_capital) * float(value) for value in values]
        for key, values in core_result.equity_percentiles.items()
    }
    original_final = float(original_curve[-1]) if original_curve else float(initial_capital)
    profitable = 100.0 * float(np.mean(np.asarray(final_equities) > float(initial_capital)))
    beat_original = 100.0 * float(np.mean(np.asarray(final_equities) > original_final))
    ruin = next(iter(core_result.risk_of_ruin.values()), 0.0) * 100.0
    dd = [float(value) * 100.0 for value in core_result.max_dd_distribution]
    return MonteCarloResult(
        n_simulations=int(core_result.n_sims),
        method=method,
        final_equities=final_equities,
        median_final=float(np.median(final_equities)) if final_equities else float(initial_capital),
        pct_5=float(np.percentile(final_equities, 5)) if final_equities else float(initial_capital),
        pct_25=float(np.percentile(final_equities, 25)) if final_equities else float(initial_capital),
        pct_75=float(np.percentile(final_equities, 75)) if final_equities else float(initial_capital),
        pct_95=float(np.percentile(final_equities, 95)) if final_equities else float(initial_capital),
        original_final=original_final,
        equity_pct_5=percentile_curves.get("p5", []),
        equity_pct_25=percentile_curves.get("p25", []),
        equity_median=percentile_curves.get("p50", []),
        equity_pct_75=percentile_curves.get("p75", []),
        equity_pct_95=percentile_curves.get("p95", []),
        dates=list(dates),
        pct_profitable=profitable,
        pct_beat_original=beat_original,
        prob_of_ruin=float(ruin),
        expected_max_dd=float(np.mean(dd)) if dd else 0.0,
        max_dd_pct_95=float(np.percentile(dd, 95)) if dd else 0.0,
        max_dd_distribution=dd,
    )


@dataclass
class SensitivityResult:
    """Results from sensitivity analysis."""
    # Base case
    original_pnl: float
    original_sharpe: float
    original_max_dd: float
    # Removing top N trades
    pnl_without_top_1: float
    pnl_without_top_3: float
    pnl_without_top_5: float
    pnl_without_top_10: float
    # Removing bottom N trades
    pnl_without_bottom_1: float
    pnl_without_bottom_3: float
    pnl_without_bottom_5: float
    pnl_without_bottom_10: float
    # Lucky trade dependency
    top_trade_contribution: float  # % of total P&L from top trade
    top_3_contribution: float
    top_10_contribution: float
    bottom_trade_contribution: float  # % from worst trade
    bottom_3_contribution: float
    # Trade removal impact
    removal_impact: list[dict]  # [{n: 1, pnl: ..., change_pct: ...}, ...]


def run_trade_shuffle_monte_carlo(
    result: ResultModel,
    n_simulations: int = 1000,
    initial_capital: float = 100000.0,
    ruin_threshold: float = 0.5,  # 50% loss = ruin
    seed: Optional[int] = None,
) -> MonteCarloResult:
    """Run Monte Carlo by shuffling trade order.
    
    This reorders the sequence of trades while keeping their P&L values,
    showing how sensitive the equity path is to trade sequencing.
    """
    from photontest.research import monte_carlo as core

    if float(initial_capital) <= 0.0:
        raise ValueError("trade Monte Carlo requires positive initial_capital")
    trades = account_trades(result.trades)
    contributions = []
    for trade in trades:
        if trade.get("pnl") is None:
            raise ValueError("trade Monte Carlo requires realized dollar pnl on every trade")
        contributions.append(float(trade["pnl"]) / float(initial_capital))
    core_result = core.monte_carlo_trades(
        contributions,
        method="shuffle",
        n_sims=int(n_simulations),
        seed=int(seed or 0),
        ruin_thresholds=(float(ruin_threshold),),
    )
    original_curve = (
        float(initial_capital)
        * np.concatenate(([1.0], 1.0 + np.cumsum(np.asarray(contributions, dtype=float))))
    ).tolist()
    trade_dates = ["start"] + [
        str(trade.get("exit_date", index)) for index, trade in enumerate(trades, start=1)
    ]
    return _adapt_core_result(
        core_result,
        method="trade_shuffle",
        initial_capital=initial_capital,
        original_curve=original_curve,
        dates=trade_dates,
    )


def run_returns_bootstrap_monte_carlo(
    result: ResultModel,
    n_simulations: int = 1000,
    initial_capital: float = 100000.0,
    ruin_threshold: float = 0.5,
    seed: Optional[int] = None,
) -> MonteCarloResult:
    """Run Monte Carlo by bootstrapping daily returns.
    
    This resamples daily returns with replacement, showing
    the range of possible outcomes from the same return distribution.
    """
    from photontest.research import monte_carlo as core

    equity = [float(value) for value in result.equity_curves.get("Combined", [])]
    if len(equity) < 2:
        return _empty_mc_result(
            n_simulations, "returns_bootstrap", result.equity_dates, initial_capital
        )
    equity_arr = np.asarray(equity, dtype=float)
    returns = np.nan_to_num(
        np.diff(equity_arr) / equity_arr[:-1], nan=0.0, posinf=0.0, neginf=0.0
    )
    core_result = core.monte_carlo_returns(
        returns,
        block_size=1,
        n_sims=int(n_simulations),
        seed=int(seed or 0),
        ruin_thresholds=(float(ruin_threshold),),
    )
    return _adapt_core_result(
        core_result,
        method="returns_bootstrap",
        initial_capital=initial_capital,
        original_curve=equity,
        dates=list(result.equity_dates),
    )


def calculate_sensitivity_analysis(
    result: ResultModel,
    initial_capital: float = 100000.0,
) -> SensitivityResult:
    """Analyze sensitivity to removal of top/bottom trades.
    
    This shows how dependent results are on a few lucky/unlucky trades.
    """
    trades = account_trades(result.trades)
    if not trades:
        return _empty_sensitivity_result()
    
    pnls = np.array([t.get('pnl', 0) for t in trades])
    total_pnl = np.sum(pnls)
    
    # Sort by P&L
    sorted_indices = np.argsort(pnls)
    top_indices = sorted_indices[::-1]  # Highest first
    bottom_indices = sorted_indices  # Lowest first
    
    # Calculate base case metrics
    equity = result.equity_curves.get("Combined", [initial_capital])
    original_max_dd = abs(min(result.drawdowns.get("Combined", [0])))
    
    # Calculate returns for Sharpe
    if len(equity) > 1:
        returns = np.diff(equity) / np.array(equity[:-1])
        returns = np.nan_to_num(returns, nan=0)
        periods_per_year = _resolve_periods_per_year(result, None, result.equity_dates)
        original_sharpe = (np.mean(returns) * periods_per_year) / (np.std(returns) * np.sqrt(periods_per_year)) if np.std(returns) > 0 else 0
    else:
        original_sharpe = 0
    
    # P&L without top N trades
    def pnl_without_top_n(n):
        mask = np.ones(len(pnls), dtype=bool)
        mask[top_indices[:n]] = False
        return np.sum(pnls[mask])
    
    def pnl_without_bottom_n(n):
        mask = np.ones(len(pnls), dtype=bool)
        mask[bottom_indices[:n]] = False
        return np.sum(pnls[mask])
    
    # Trade contribution calculations
    top_contributions = np.cumsum(pnls[top_indices])
    bottom_contributions = np.cumsum(pnls[bottom_indices])
    
    # Build removal impact table
    removal_impact = []
    for n in [1, 3, 5, 10, 20]:
        if n <= len(pnls):
            new_pnl = pnl_without_top_n(n)
            removal_impact.append({
                "type": f"Remove top {n}",
                "n": n,
                "new_pnl": new_pnl,
                "change": new_pnl - total_pnl,
                "change_pct": ((new_pnl - total_pnl) / abs(total_pnl) * 100) if total_pnl != 0 else 0,
            })
    
    for n in [1, 3, 5, 10]:
        if n <= len(pnls):
            new_pnl = pnl_without_bottom_n(n)
            removal_impact.append({
                "type": f"Remove bottom {n}",
                "n": n,
                "new_pnl": new_pnl,
                "change": new_pnl - total_pnl,
                "change_pct": ((new_pnl - total_pnl) / abs(total_pnl) * 100) if total_pnl != 0 else 0,
            })
    
    return SensitivityResult(
        original_pnl=total_pnl,
        original_sharpe=original_sharpe,
        original_max_dd=original_max_dd * 100,
        pnl_without_top_1=pnl_without_top_n(1) if len(pnls) >= 1 else total_pnl,
        pnl_without_top_3=pnl_without_top_n(3) if len(pnls) >= 3 else total_pnl,
        pnl_without_top_5=pnl_without_top_n(5) if len(pnls) >= 5 else total_pnl,
        pnl_without_top_10=pnl_without_top_n(10) if len(pnls) >= 10 else total_pnl,
        pnl_without_bottom_1=pnl_without_bottom_n(1) if len(pnls) >= 1 else total_pnl,
        pnl_without_bottom_3=pnl_without_bottom_n(3) if len(pnls) >= 3 else total_pnl,
        pnl_without_bottom_5=pnl_without_bottom_n(5) if len(pnls) >= 5 else total_pnl,
        pnl_without_bottom_10=pnl_without_bottom_n(10) if len(pnls) >= 10 else total_pnl,
        top_trade_contribution=(pnls[top_indices[0]] / abs(total_pnl) * 100) if total_pnl != 0 and len(pnls) > 0 else 0,
        top_3_contribution=(top_contributions[min(2, len(pnls)-1)] / abs(total_pnl) * 100) if total_pnl != 0 and len(pnls) >= 3 else 0,
        top_10_contribution=(top_contributions[min(9, len(pnls)-1)] / abs(total_pnl) * 100) if total_pnl != 0 and len(pnls) >= 10 else 0,
        bottom_trade_contribution=(pnls[bottom_indices[0]] / abs(total_pnl) * 100) if total_pnl != 0 and len(pnls) > 0 else 0,
        bottom_3_contribution=(bottom_contributions[min(2, len(pnls)-1)] / abs(total_pnl) * 100) if total_pnl != 0 and len(pnls) >= 3 else 0,
        removal_impact=removal_impact,
    )


def calculate_probability_of_target(
    mc_result: MonteCarloResult,
    target_return_pct: float,
    initial_capital: float = 100000.0,
) -> float:
    """Calculate probability of achieving a target return."""
    target_equity = initial_capital * (1 + target_return_pct / 100)
    prob = sum(1 for eq in mc_result.final_equities if eq >= target_equity) / len(mc_result.final_equities) * 100
    return prob


def _empty_mc_result(n_sims: int, method: str, dates: list[str], initial: float) -> MonteCarloResult:
    """Create empty Monte Carlo result when no data available."""
    n = len(dates) if dates else 1
    return MonteCarloResult(
        n_simulations=n_sims,
        method=method,
        final_equities=[initial],
        median_final=initial,
        pct_5=initial,
        pct_25=initial,
        pct_75=initial,
        pct_95=initial,
        original_final=initial,
        equity_pct_5=[initial] * n,
        equity_pct_25=[initial] * n,
        equity_median=[initial] * n,
        equity_pct_75=[initial] * n,
        equity_pct_95=[initial] * n,
        dates=dates,
        pct_profitable=0,
        pct_beat_original=0,
        prob_of_ruin=0,
        expected_max_dd=0,
        max_dd_pct_95=0,
    )


def _empty_sensitivity_result() -> SensitivityResult:
    """Create empty sensitivity result when no trades."""
    return SensitivityResult(
        original_pnl=0, original_sharpe=0, original_max_dd=0,
        pnl_without_top_1=0, pnl_without_top_3=0, pnl_without_top_5=0, pnl_without_top_10=0,
        pnl_without_bottom_1=0, pnl_without_bottom_3=0, pnl_without_bottom_5=0, pnl_without_bottom_10=0,
        top_trade_contribution=0, top_3_contribution=0, top_10_contribution=0,
        bottom_trade_contribution=0, bottom_3_contribution=0,
        removal_impact=[],
    )
