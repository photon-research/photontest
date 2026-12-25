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
import re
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
    unread: Dict[str, int] = field(default_factory=dict)  # rows left out, by what could not be read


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
    "entry_date": ["DateIn", "EntryDate", "entry_date", "OpenDate", "open_date", "Entry", "entry_time"],
    "exit_date": ["DateOut", "ExitDate", "exit_date", "CloseDate", "close_date", "Exit", "exit_time"],
    "pnl": ["Profit", "PnL", "pnl", "P&L", "NetProfit", "net_profit", "Gain"],
    "entry_price": ["EntryPrice", "PriceIn", "entry_price", "OpenPrice", "Entry Price"],
    "exit_price": ["ExitPrice", "PriceOut", "exit_price", "ClosePrice", "Exit Price"],
    "shares": ["Shares", "QtyIn", "shares", "Qty", "qty", "Quantity", "quantity"],
    "bars_held": ["Bars", "BarsHeld", "bars_held", "Duration", "HoldingPeriod"],
}

# A list of orders or fills has one day and one price in each row
ORDER_ALIASES = {
    "day": ["transaction_time", "Date", "Day", "Time"],  # the first is Alpaca's
    "symbol": COLUMN_ALIASES["symbol"],
    "side": COLUMN_ALIASES["side"],
    "shares": COLUMN_ALIASES["shares"],
    "price": ["Price"],
    "strategy": COLUMN_ALIASES["strategy"],
}


def read_csv(path, **options) -> pd.DataFrame:
    """The cells as they are written: a symbol named NA or TRUE stays a symbol."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, **options)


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
    
    if all(find_column(df, target) for target in ("strategy", "symbol", "entry_date", "exit_date", "pnl")):
        return "custom"
    
    return "unknown"


def find_column(df: pd.DataFrame, target: str, aliases: Dict[str, List[str]] = COLUMN_ALIASES) -> Optional[str]:
    """The file's column for a field: the first of its names there is, else one that differs only in case, spaces or underscores."""
    plain = {re.sub(r"[\s_]", "", str(column)).casefold(): column for column in reversed(df.columns)}
    names = aliases.get(target, [])
    return next((name for name in names if name in df.columns),
                next((plain[key] for name in names if (key := re.sub(r"[\s_]", "", name).casefold()) in plain), None))


def parse_profit(value: Any) -> float:
    """A number that may be written with $, thousands commas and, below zero, in parentheses. NaN when it is none; 12,5 is none."""
    text = re.sub(r",(?=\d{3}(?!\d))", "", re.sub(r"[$\s]", "", str(value)))
    try:
        return -float(text[1:-1]) if text.startswith("(") and text.endswith(")") else float(text)
    except ValueError:
        return float("nan")


_SHORT_DAY = r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?!\d)"


def parse_days(values: pd.Series, *, day_first: bool = False, zone: Optional[str] = None) -> pd.Series:
    """The days of a column, NaT where there is none. 5/1/24 is 1 May, or 5 January with ``day_first``. ``zone`` is where the day
    of a time with a UTC offset is counted (UTC when not given)."""
    text = values.astype(str).str.strip()
    parts = text.str.extract(_SHORT_DAY).astype(float)
    if parts.notna().any(axis=None):
        first, second, year = parts[0], parts[1], parts[2]
        return pd.to_datetime(pd.DataFrame({
            "year": year.where(year >= 100, year + np.where(year < 69, 2000, 1900)),
            "month": second if day_first else first, "day": first if day_first else second}), errors="coerce")
    days = pd.to_datetime(text, errors="coerce", utc=True, format="ISO8601")
    days = days.fillna(pd.to_datetime(text.where(days.isna(), None), errors="coerce", utc=True, format="mixed"))
    if zone and text.str.contains(r"\d:\d\d.*(?:Z|[+-]\d\d:?\d\d)$").any():
        days = days.dt.tz_convert(zone)
    return days.dt.tz_localize(None).dt.normalize()


def parse_date(value: Any) -> str:
    """One day as YYYY-MM-DD, or '' when it is none."""
    day = parse_days(pd.Series([value]))[0]
    return "" if pd.isna(day) else day.strftime("%Y-%m-%d")


def parse_side(value: Any) -> str:
    """'long' or 'short', '' when the file does not say, else the word itself ('skip long' in a RealTest list)."""
    text = str(value).lower().strip()
    if text in ("long", "buy", "1", "+1"):
        return "long"
    if text in ("short", "sell", "-1"):
        return "short"
    return "" if text in ("", "nan", "none", "n/a") else text


def read_columns(df: pd.DataFrame, aliases: Dict[str, List[str]] = COLUMN_ALIASES, *, day_first: Optional[bool] = None,
                 zone: Optional[str] = None) -> pd.DataFrame:
    """The columns of ``aliases`` that the file has, under our names: numbers, days, sides and words. What a cell does not
    say stays empty (NaN, NaT, ''): no number becomes 0 and no side becomes long. All days of a file are written one way: month
    first (5/1/24 is 1 May), unless ``day_first`` or a first number above 12 says otherwise. ``zone`` as in ``parse_days``."""
    found = {target: df[column] for target in aliases if (column := find_column(df, target, aliases)) is not None}
    days = [target for target in found if target == "day" or target.endswith("_date")]
    if day_first is None:
        day_first = any((found[target].astype(str).str.extract(_SHORT_DAY)[0].astype(float) > 12).any() for target in days)
    return pd.DataFrame({
        target: parse_days(values, day_first=day_first, zone=zone) if target in days else values.map(parse_side) if target == "side"
        else values.fillna("").astype(str).str.strip() if target in ("strategy", "symbol") else values.map(parse_profit).astype(float)
        for target, values in found.items()}, index=df.index)


def read_trades(df: pd.DataFrame) -> tuple:
    """The closed trades of a list, and how many rows it leaves out by what could not be read in them. RealTest's Skip rows are
    no trades, so they are not counted."""
    table = read_columns(df).reindex(columns=list(COLUMN_ALIASES))
    table = table[~table["side"].fillna("").astype(str).str.startswith("skip")]
    lacks = {"no symbol": table["symbol"].fillna("") == "", "no exit day": table["exit_date"].isna(), "no profit": table["pnl"].isna()}
    unread, good = {}, pd.Series(True, index=table.index)
    for reason, rows in lacks.items():
        if (rows & good).any():
            unread[reason] = int((rows & good).sum())
        good &= ~rows
    table = table[good]
    table = table.assign(strategy=table["strategy"].fillna("").replace("", "Unknown"), side=table["side"].fillna(""), **{
        name: table[name].dt.strftime("%Y-%m-%d").fillna("") if table[name].notna().any() else "" for name in ("entry_date", "exit_date")})
    numbers = {"pnl": float, "entry_price": float, "exit_price": float, "shares": float, "bars_held": int}
    return [{**row, **{name: None if pd.isna(row[name]) else kind(row[name]) for name, kind in numbers.items()}}
            for row in table.to_dict("records")], unread


def normalize_trades(df: pd.DataFrame, format_type: str) -> List[Dict[str, Any]]:
    """The closed trades of a list in any supported format, in one shape."""
    return read_trades(df)[0]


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
    
    df = read_csv(path)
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
    
    trades, unread = read_trades(df)
    if not trades:
        raise ValueError("No trade could be read" + (f" ({', '.join(f'{reason}: {count}' for reason, count in unread.items())})" if unread else ""))
    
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
        unread=unread,
    )


def preview_csv(path: str, rows: int = 5) -> tuple:
    """Preview a CSV file and detect its format.
    
    Returns:
        (df_preview, format_detected, column_info)
    """
    df = read_csv(path, nrows=rows)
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
