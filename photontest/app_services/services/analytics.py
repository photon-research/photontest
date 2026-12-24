"""Analytics calculations for results analysis."""
from __future__ import annotations

from calendar import month_abbr
import json
from typing import Any, Optional

import numpy as np

from ..domain.models import ResultModel
from photontest.metrics.calculator import MetricsCalculator, bar_table, stored_row, total_return


def account_trades(trades: list[dict]) -> list[dict]:
    """Trades that move the account: tracker trades (account_participating False) do not."""
    return [t for t in trades if t.get("account_participating") is not False]

def calculate_trade_statistics(trades: list[dict]) -> dict:
    """Calculate comprehensive trade statistics."""
    trades = account_trades(trades)
    if not trades:
        return {
            "total_trades": 0,
            "winners": 0,
            "losers": 0,
            "win_rate": 0,
            "avg_win": 0,
            "avg_loss": 0,
            "profit_factor": 0,
            "expectancy": 0,
            "total_pnl": 0,
            "avg_pnl": 0,
            "max_win": 0,
            "max_loss": 0,
            "avg_bars_held": 0,
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
        }
    
    pnls = [t.get('pnl', 0) for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p < 0]
    bars_held = [t.get('bars_held', 0) for t in trades]
    
    total_trades = len(trades)
    win_count = len(winners)
    loss_count = len(losers)
    win_rate = win_count / total_trades if total_trades > 0 else 0
    
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0
    
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    total_pnl = sum(pnls)
    avg_pnl = np.mean(pnls) if pnls else 0
    
    # Expectancy = (Win Rate × Avg Win) - (Loss Rate × |Avg Loss|)
    expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)
    
    # Calculate max consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    current_wins = 0
    current_losses = 0
    
    for pnl in pnls:
        if pnl > 0:
            current_wins += 1
            current_losses = 0
            max_consec_wins = max(max_consec_wins, current_wins)
        elif pnl < 0:
            current_losses += 1
            current_wins = 0
            max_consec_losses = max(max_consec_losses, current_losses)
        else:
            current_wins = 0
            current_losses = 0
    
    return {
        "total_trades": total_trades,
        "winners": win_count,
        "losers": loss_count,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor if profit_factor != float('inf') else 999.99,
        "expectancy": expectancy,
        "total_pnl": total_pnl,
        "avg_pnl": avg_pnl,
        "max_win": max(pnls) if pnls else 0,
        "max_loss": min(pnls) if pnls else 0,
        "avg_bars_held": np.mean(bars_held) if bars_held else 0,
        "max_consecutive_wins": max_consec_wins,
        "max_consecutive_losses": max_consec_losses,
    }

def result_series(result: ResultModel) -> dict[str, Any]:
    """The curves of a stored run and how its percentages are measured, as PhotonDesk keeps them."""
    return {"dates": result.equity_dates, "curves": result.equity_curves,
            "realtest_accounting": result.realtest_accounting, "strategy_percent": result.strategy_percent}


def calculate_monthly_returns(result: ResultModel) -> dict[str, dict[str, float]]:
    """The account's monthly returns as {year: {month: return}}, on the money its percentages are of."""
    row = stored_row(result_series(result))
    returns = bar_table(row)["return"]
    out: dict[str, dict[str, float]] = {}
    for (year, month), part in returns.groupby([returns.index.year, returns.index.month]):
        out.setdefault(str(year), {})[month_abbr[month]] = total_return(part, row.get("realtest_compounded") is not False)
    return out

def calculate_symbol_performance(trades: list[dict]) -> list[dict]:
    """Calculate performance metrics per symbol.
    
    Returns list of dicts sorted by total P&L (descending).
    """
    if not trades:
        return []
    
    # Group trades by symbol
    symbol_trades = {}
    for t in trades:
        sym = t.get('symbol', 'Unknown')
        if sym not in symbol_trades:
            symbol_trades[sym] = []
        symbol_trades[sym].append(t)
    
    total_portfolio_pnl = sum(t.get('pnl', 0) for t in trades)
    
    results = []
    for symbol, sym_trades in symbol_trades.items():
        pnls = [t.get('pnl', 0) for t in sym_trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p < 0]
        total_pnl = sum(pnls)
        
        results.append({
            "symbol": symbol,
            "trades": len(sym_trades),
            "total_pnl": total_pnl,
            "win_rate": len(winners) / len(pnls) if pnls else 0,
            "avg_pnl": np.mean(pnls) if pnls else 0,
            "max_win": max(pnls) if pnls else 0,
            "max_loss": min(pnls) if pnls else 0,
            "avg_bars": np.mean([t.get('bars_held', 0) for t in sym_trades]),
            "contribution": total_pnl / abs(total_portfolio_pnl) if total_portfolio_pnl != 0 else 0,
            "winners": len(winners),
            "losers": len(losers),
        })
    
    # Sort by total P&L descending
    results.sort(key=lambda x: x["total_pnl"], reverse=True)
    return results


def stored_returns(series: dict, strategies: Any = ()) -> np.ndarray:
    """The account's growth from bar to bar, on the money its percentages are of; a deposit or a withdrawal is neither a
    gain nor a loss. ``strategies`` are the run's strategies."""
    if not series.get("realtest_accounting") and any(s.get("owner_cash_in_out") for s in strategies or []):
        raise ValueError("this run has deposits or withdrawals and no saved returns without them, so this analysis "
                         "would count them as gains or losses. A Monte Carlo can shuffle its trades instead")
    account = MetricsCalculator({**stored_row(series), "bar_dates": None})
    growth = account.growth
    if account.compounded:
        return np.nan_to_num(account.returns[len(account.returns) - len(growth) + 1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(growth[1:] / growth[:-1] - 1.0, nan=0.0, posinf=0.0, neginf=0.0)


def result_returns(result: ResultModel) -> np.ndarray:
    """``stored_returns`` of a stored run."""
    config = json.loads((result.resolved_portfolio or {}).get("canonical_json") or "{}")
    return stored_returns(result_series(result), config.get("strategies"))


def account_curves(result: ResultModel) -> tuple[list[float], list[float]]:
    """The account without its deposits and withdrawals, twice: by its profits in dollars, and by its returns."""
    equity = list(result.equity_curves.get("Combined", []))
    if len(equity) < 2:
        return equity, equity
    profit = (result.realtest_accounting or {}).get("realtest_period_profit")
    returns = result_returns(result)
    if profit is None:
        return equity, equity
    dollars = equity[0] + np.r_[0.0, np.cumsum(np.asarray(profit, dtype=float)[1:])]
    return dollars.tolist(), (equity[0] * np.cumprod(np.r_[1.0, 1.0 + returns])).tolist()
