"""Trade import service for external trade lists.

Supports RealTest format, PhotonTest format, and auto-detection.
Converts trade lists to ResultModel for full analysis compatibility.
"""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import json
import uuid

from ...metrics.calculator import calendar_periods_per_year


@dataclass
class ImportedTradeList:
    """Represents an imported external trade list."""
    id: str
    name: str
    source_path: str
    format_detected: str  # 'realtest', 'photontest', 'custom'
    initial_capital: float
    trades: List[Dict[str, Any]]
    equity_dates: List[str]
    equity_curve: List[float]
    drawdowns: List[float]
    metrics: Dict[str, Any]
    strategies: List[str]
    symbols: List[str]
    trade_count: int
    date_range: tuple  # (start_date, end_date)
    import_date: str = field(default_factory=lambda: datetime.now().isoformat())


# RealTest format columns
RT_REQUIRED = ["Strategy", "Symbol", "Side", "DateIn", "DateOut", "Profit"]
RT_OPTIONAL = ["QtyIn", "PriceIn", "PriceOut", "Bars"]

# PhotonTest format columns
PT_REQUIRED = ["Strategy", "Symbol", "Side", "EntryDate", "ExitDate", "PnL"]
PT_OPTIONAL = ["EntryPrice", "ExitPrice", "Shares", "BarsHeld", "EntryDateIdx", "ExitDateIdx"]

# Generic column mappings for auto-detection
COLUMN_ALIASES = {
    "strategy": ["Strategy", "strategy", "StrategyName", "strategy_name"],
    "symbol": ["Symbol", "symbol", "Ticker", "ticker", "Asset"],
    "side": ["Side", "side", "Direction", "direction", "Type"],
    "entry_date": ["DateIn", "EntryDate", "entry_date", "OpenDate", "open_date", "Entry"],
    "exit_date": ["DateOut", "ExitDate", "exit_date", "CloseDate", "close_date", "Exit"],
    "pnl": ["Profit", "PnL", "pnl", "P&L", "NetProfit", "net_profit", "Gain"],
    "entry_price": ["EntryPrice", "PriceIn", "entry_price", "OpenPrice", "Entry Price"],
    "exit_price": ["ExitPrice", "PriceOut", "exit_price", "ClosePrice", "Exit Price"],
    "shares": ["Shares", "QtyIn", "shares", "Qty", "qty", "Quantity"],
    "bars_held": ["Bars", "BarsHeld", "bars_held", "Duration", "HoldingPeriod"],
}


def detect_format(df: pd.DataFrame) -> str:
    """Auto-detect CSV format based on column names."""
    cols = set(df.columns)
    
    # Check RealTest format
    rt_match = sum(1 for c in RT_REQUIRED if c in cols)
    if rt_match >= 5:
        return "realtest"
    
    # Check PhotonTest format
    pt_match = sum(1 for c in PT_REQUIRED if c in cols)
    if pt_match >= 5:
        return "photontest"
    
    # Check for common aliases
    found = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in cols:
                found[target] = alias
                break
    
    required = ["strategy", "symbol", "entry_date", "exit_date", "pnl"]
    if all(r in found for r in required):
        return "custom"
    
    return "unknown"


def find_column(df: pd.DataFrame, target: str) -> Optional[str]:
    """Find a column matching the target field using aliases."""
    for alias in COLUMN_ALIASES.get(target, []):
        if alias in df.columns:
            return alias
    return None


def parse_profit(value: Any) -> float:
    """Parse profit values that may include $ signs and parentheses."""
    if pd.isna(value):
        return 0.0
    s = str(value).strip()
    s = s.replace("$", "").replace(",", "")
    # Handle parentheses for negative: ($123.45) -> -123.45
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError:
        return 0.0

def _number(value: Any) -> float:
    """A numeric cell, 0.0 when empty or not a number."""
    number = pd.to_numeric(value, errors="coerce")
    return 0.0 if pd.isna(number) else float(number)


def parse_date(value: Any) -> str:
    """Parse date-like values into ISO YYYY-MM-DD, or '' if invalid."""
    if value is None or pd.isna(value):
        return ""
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return ""
    return dt.strftime("%Y-%m-%d")

def parse_side(value: Any) -> str:
    """Normalize side to 'long' or 'short'."""
    if value is None or pd.isna(value):
        return "long"
    s = str(value).lower().strip()
    if s in ("long", "buy", "1", "+1"):
        return "long"
    if s in ("short", "sell", "-1"):
        return "short"
    return s


def normalize_trades(df: pd.DataFrame, format_type: str) -> List[Dict[str, Any]]:
    """Normalize trades from any supported format to common schema."""
    trades = []
    
    if format_type == "realtest":
        # Use column aliases for flexible column matching
        shares_col = find_column(df, "shares") or "QtyIn"
        bars_col = find_column(df, "bars_held") or "Bars"
        entry_col = find_column(df, "entry_price") or "PriceIn"
        exit_col = find_column(df, "exit_price") or "PriceOut"
        for _, row in df.iterrows():
            trades.append({
                "strategy": str(row.get("Strategy", "Unknown")),
                "symbol": str(row.get("Symbol", "")),
                "side": parse_side(row.get("Side", "long")),
                "entry_date": parse_date(row.get("DateIn", "")),
                "exit_date": parse_date(row.get("DateOut", "")),
                "pnl": parse_profit(row.get("Profit", 0)),
                "entry_price": _number(row.get(entry_col)),
                "exit_price": _number(row.get(exit_col)),
                "shares": _number(row.get(shares_col)),
                "bars_held": int(_number(row.get(bars_col))),
            })
    
    elif format_type == "photontest":
        # Use column aliases for flexible column matching
        shares_col = find_column(df, "shares") or "Shares"
        bars_col = find_column(df, "bars_held") or "BarsHeld"
        for _, row in df.iterrows():
            trades.append({
                "strategy": str(row.get("Strategy", "Unknown")),
                "symbol": str(row.get("Symbol", "")),
                "side": parse_side(row.get("Side", "long")),
                "entry_date": parse_date(row.get("EntryDate", "")),
                "exit_date": parse_date(row.get("ExitDate", "")),
                "pnl": _number(row.get("PnL")),
                "entry_price": _number(row.get("EntryPrice")),
                "exit_price": _number(row.get("ExitPrice")),
                "shares": _number(row.get(shares_col)),
                "bars_held": int(_number(row.get(bars_col))),
            })
    
    else:  # custom - use column mapping
        col_map = {target: find_column(df, target) for target in COLUMN_ALIASES}
        for _, row in df.iterrows():
            trades.append({
                "strategy": str(row.get(col_map.get("strategy"), "Unknown") or "Unknown"),
                "symbol": str(row.get(col_map.get("symbol"), "") or ""),
                "side": parse_side(row.get(col_map.get("side"), "long")),
                "entry_date": parse_date(row.get(col_map.get("entry_date"), "")),
                "exit_date": parse_date(row.get(col_map.get("exit_date"), "")),
                "pnl": parse_profit(row.get(col_map.get("pnl"), 0)),
                "entry_price": _number(row.get(col_map.get("entry_price"))),
                "exit_price": _number(row.get(col_map.get("exit_price"))),
                "shares": _number(row.get(col_map.get("shares"))),
                "bars_held": int(_number(row.get(col_map.get("bars_held")))),
            })
    
    # Filter valid trades
    trades = [t for t in trades if t["exit_date"] and t["symbol"]]
    return trades


def build_equity_curve(trades: List[Dict], initial_capital: float) -> tuple:
    """Build equity curve and drawdowns from trade list.
    
    The curve has a point on every business day (and every exit date) from the
    day before the first exit, so daily statistics are not computed on exit-date
    steps.

    Returns:
        (dates, equity_values, drawdowns)
    """
    if not trades:
        return [], [initial_capital], [0.0]
    
    pnl = pd.Series(
        [float(t["pnl"]) for t in trades], index=pd.to_datetime([t["exit_date"] for t in trades])
    ).groupby(level=0).sum()
    start = pnl.index[0] - pd.Timedelta(days=1)
    grid = pnl.index.union(pd.bdate_range(start, pnl.index[-1])).union([start])
    equity = (initial_capital + pnl.reindex(grid, fill_value=0.0).cumsum()).tolist()
    dates = grid.strftime("%Y-%m-%d").tolist()

    # Calculate drawdowns
    eq_arr = np.asarray(equity, dtype=float)
    running_max = np.maximum.accumulate(eq_arr)
    with np.errstate(divide='ignore', invalid='ignore'):
        dd = (eq_arr - running_max) / running_max
    drawdowns = np.nan_to_num(dd, nan=0.0, posinf=0.0, neginf=0.0).tolist()
    
    return dates, equity, drawdowns


def calculate_metrics(trades: List[Dict], equity: List[float], initial_capital: float,
                      dates: Optional[List[str]] = None) -> Dict:
    """Calculate portfolio metrics from trades and equity."""
    if not trades or len(equity) < 2 or initial_capital <= 0:
        return {
            "Total Return": 0,
            "Total P&L": 0,
            "Sharpe Ratio": 0,
            "Max Drawdown": 0,
            "Win Rate": 0,
            "Profit Factor": 0,
            "Total Trades": len(trades) if trades else 0,
            "Winners": 0,
            "Losers": 0,
            "Avg Win": 0,
            "Avg Loss": 0,
            "Avg Trade": 0,
            "Gross Profit": 0,
            "Gross Loss": 0,
            "Final Equity": equity[-1] if equity else initial_capital,
        }
    
    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p < 0]
    
    total_pnl = sum(pnls)
    total_return = total_pnl / initial_capital if initial_capital > 0 else 0
    
    # Calculate returns from equity
    eq_arr = np.asarray(equity, dtype=float)
    returns = np.diff(eq_arr) / eq_arr[:-1]
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]
    
    # Sharpe (annualized on the curve's own daily calendar)
    if len(returns) > 1 and np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(calendar_periods_per_year(dates))
    else:
        sharpe = 0.0
    
    # Max drawdown
    running_max = np.maximum.accumulate(eq_arr)
    with np.errstate(divide='ignore', invalid='ignore'):
        dd = (eq_arr - running_max) / running_max
    dd = np.nan_to_num(dd, nan=0.0, posinf=0.0, neginf=0.0)
    max_dd = abs(float(np.min(dd))) if len(dd) > 0 else 0
    
    # Win rate
    win_rate = len(winners) / len(pnls) if pnls else 0
    
    # Profit factor
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    
    # Average trade
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0
    avg_trade = np.mean(pnls) if pnls else 0
    
    return {
        "Total Return": total_return,
        "Total P&L": total_pnl,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
        "Win Rate": win_rate,
        "Profit Factor": profit_factor,
        "Total Trades": len(trades),
        "Winners": len(winners),
        "Losers": len(losers),
        "Avg Win": avg_win,
        "Avg Loss": avg_loss,
        "Avg Trade": avg_trade,
        "Gross Profit": gross_profit,
        "Gross Loss": gross_loss,
        "Final Equity": equity[-1] if equity else initial_capital,
    }


def load_trade_csv(
    path: str,
    *,
    format_type: str = "auto",
    initial_capital: float = 100000.0,
    name: Optional[str] = None,
) -> ImportedTradeList:
    """Load and process a trade list CSV.
    
    Args:
        path: Path to CSV file
        format_type: 'auto', 'realtest', 'photontest', or 'custom'
        initial_capital: Starting capital for equity calculation
        name: Display name (defaults to filename)
    
    Returns:
        ImportedTradeList with all analysis data
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    # Read CSV
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("CSV file is empty")
    
    # Detect format
    if format_type == "auto":
        format_type = detect_format(df)
    
    if format_type == "unknown":
        raise ValueError(
            f"Could not detect trade list format. "
            f"Expected columns like: {RT_REQUIRED} (RealTest) or {PT_REQUIRED} (PhotonTest)"
        )
    
    # Normalize trades
    trades = normalize_trades(df, format_type)
    if not trades:
        raise ValueError("No valid trades found in file")
    
    # Build equity curve
    dates, equity, drawdowns = build_equity_curve(trades, initial_capital)
    
    # Calculate metrics
    metrics = calculate_metrics(trades, equity, initial_capital, dates)
    
    # Extract metadata
    strategies = sorted(set(t["strategy"] for t in trades))
    symbols = sorted(set(t["symbol"] for t in trades))
    exit_dates = [t["exit_date"] for t in trades if t["exit_date"]]
    date_range = (min(exit_dates), max(exit_dates)) if exit_dates else ("", "")
    
    return ImportedTradeList(
        id=f"import_{uuid.uuid4().hex[:8]}",
        name=name or path_obj.stem,
        source_path=str(path_obj.absolute()),
        format_detected=format_type,
        initial_capital=initial_capital,
        trades=trades,
        equity_dates=dates,
        equity_curve=equity,
        drawdowns=drawdowns,
        metrics=metrics,
        strategies=strategies,
        symbols=symbols,
        trade_count=len(trades),
        date_range=date_range,
    )


def preview_csv(path: str, rows: int = 5) -> tuple:
    """Preview a CSV file and detect its format.
    
    Returns:
        (df_preview, format_detected, column_info)
    """
    df = pd.read_csv(path, nrows=rows)
    # Format detection only needs column names; avoid full file read
    format_type = detect_format(df)
    
    col_info = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                col_info[target] = alias
                break
    
    return df, format_type, col_info


def _compute_strategy_equity_from_trades(
    trades: List[Dict], strategy_name: str, dates: List[str], initial_capital: float
) -> List[float]:
    """Step 12: Compute per-strategy equity curve by accumulating PnL on exit_date."""
    # Filter trades for this strategy
    strat_trades = [t for t in trades if t.get("strategy") == strategy_name]
    if not strat_trades:
        return []
    
    # Build date -> cumulative PnL mapping
    date_pnl = {}
    for t in strat_trades:
        exit_date = t.get("exit_date", "")
        if exit_date:
            d = str(exit_date)[:10]
            date_pnl[d] = date_pnl.get(d, 0) + t.get("pnl", 0)
    
    # Build equity curve aligned to dates
    equity = []
    running_capital = initial_capital
    for d in dates:
        running_capital += date_pnl.get(d, 0)
        equity.append(running_capital)
    
    return equity


def _compute_drawdown(equity: List[float]) -> List[float]:
    """Compute drawdown series from equity curve."""
    if not equity:
        return []
    peak = equity[0]
    drawdowns = []
    for val in equity:
        if val > peak:
            peak = val
        dd = (val - peak) / peak if peak > 0 else 0
        drawdowns.append(dd)
    return drawdowns


def to_result_model(imported: ImportedTradeList):
    """Convert ImportedTradeList to ResultModel for analysis compatibility."""
    from ..domain.models import ResultModel
    
    # Build strategy metrics
    strategy_pnl = {}
    for t in imported.trades:
        s = t["strategy"]
        strategy_pnl[s] = strategy_pnl.get(s, 0) + t["pnl"]
    
    strategy_metrics = []
    for s in imported.strategies:
        s_trades = [t for t in imported.trades if t["strategy"] == s]
        s_pnls = [t["pnl"] for t in s_trades]
        s_winners = len([p for p in s_pnls if p > 0])
        strategy_metrics.append({
            "name": s,
            "Total P&L": sum(s_pnls),
            "Trades": len(s_trades),
            "Win Rate": s_winners / len(s_trades) if s_trades else 0,
        })
    
    # Step 12: Build per-strategy equity curves from trades
    equity_curves = {"Combined": imported.equity_curve}
    drawdowns = {"Combined": imported.drawdowns}
    
    # Compute per-strategy equity by accumulating PnL on exit_date
    if len(imported.strategies) > 1:
        for strat_name in imported.strategies:
            strat_eq = _compute_strategy_equity_from_trades(
                imported.trades, strat_name, imported.equity_dates, imported.initial_capital
            )
            if strat_eq:
                equity_curves[f"Strategy: {strat_name} [alloc]"] = strat_eq
                # Compute drawdown for this strategy
                strat_dd = _compute_drawdown(strat_eq)
                drawdowns[f"Strategy: {strat_name} [alloc]"] = strat_dd
    
    # Convert trades to ResultModel format
    result_trades = []
    for t in imported.trades:
        result_trades.append({
            "symbol": t["symbol"],
            "strategy": t["strategy"],
            "side": t["side"],
            "entry_date": t["entry_date"],
            "exit_date": t["exit_date"],
            "entry_price": t.get("entry_price", 0),
            "exit_price": t.get("exit_price", 0),
            "pnl": t["pnl"],
            "bars_held": t.get("bars_held", 0),
            "shares": t.get("shares", 0),
        })
    
    return ResultModel(
        run_id=imported.id,
        equity_dates=imported.equity_dates,
        equity_curves=equity_curves,
        drawdowns=drawdowns,
        portfolio_metrics=imported.metrics,
        strategy_metrics=strategy_metrics,
        trades=result_trades,
    )
