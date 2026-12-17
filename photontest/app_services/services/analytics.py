"""Analytics calculations for results analysis."""
from __future__ import annotations

from datetime import datetime

import numpy as np

from ..domain.models import ResultModel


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

def calculate_daily_returns(result: ResultModel) -> tuple[list[str], list[float]]:
    """Calculate daily returns from equity curve.

    Intraday curves are reduced to each day's last mark first; when the first day
    has several bars, its first mark is the base of that day's return.
    """
    curve = result.equity_curves.get("Combined", [])
    days = [str(d)[:10] for d in result.equity_dates]
    equity, dates = [], []
    for day, value in zip(days, curve):
        if dates and dates[-1] == day:
            equity[-1] = value
        else:
            equity.append(value)
            dates.append(day)
    if len(days) > 1 and len(curve) > 1 and days[0] == days[1]:
        equity.insert(0, curve[0])
        dates.insert(0, days[0])
    
    if len(equity) < 2:
        return [], []
    
    returns = []
    ret_dates = []
    for i in range(1, len(equity)):
        if equity[i-1] != 0:
            ret = (equity[i] / equity[i-1]) - 1
        else:
            ret = 0
        returns.append(ret)
        ret_dates.append(dates[i])
    
    return ret_dates, returns

def calculate_monthly_returns(result: ResultModel) -> dict[str, dict[str, float]]:
    """Calculate monthly returns as {year: {month: return}}.
    
    Returns a nested dict for easy heatmap rendering.
    """
    dates, returns = calculate_daily_returns(result)
    if not returns:
        return {}
    
    # Group returns by year-month
    monthly_rets = {}
    for date_str, ret in zip(dates, returns):
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            year = str(dt.year)
            month = dt.strftime("%b")  # Jan, Feb, etc.
            
            if year not in monthly_rets:
                monthly_rets[year] = {}
            if month not in monthly_rets[year]:
                monthly_rets[year][month] = []
            monthly_rets[year][month].append(ret)
        except (ValueError, TypeError):
            continue
    
    # Convert daily returns to monthly returns (compounded)
    result_dict = {}
    for year, months in monthly_rets.items():
        result_dict[year] = {}
        for month, rets in months.items():
            # Compound daily returns: prod(1 + r) - 1
            compound = 1.0
            for r in rets:
                compound *= (1 + r)
            result_dict[year][month] = compound - 1
    
    return result_dict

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
