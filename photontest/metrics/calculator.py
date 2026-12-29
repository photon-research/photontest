"""
Core MetricsCalculator - Unified interface for all PhotonTest engine outputs

Invariants / gotchas:
- `exposure` is a gross exposure **fraction series** (0..1 typical) aligned to `equity_curve`.
- Prefer engine-provided `gross_exposure_frac`/`net_exposure_frac` when present; never treat
  raw position counts as exposure.
- Intraday results are aggregated to session closes for risk metrics; exposure
  statistics retain every bar, including holdings closed before the session end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import TYPE_CHECKING, Dict, List, Any, Optional, Union

from .trade_metrics import closed_trades

if TYPE_CHECKING:
    from .intraday_aggregation import _ReportSessionCache

# RealTest accounting a Test result carries (engine/results.py); every metric surface keeps it so the
# testlist, Desk and sweep answer from the same series (Wave D2).
REALTEST_ACCOUNTING_KEYS = (
    "realtest_compounded", "realtest_drawdown_compounded", "realtest_start_equity",
    "realtest_first_entry_date", "realtest_period_profit", "realtest_period_allocation",
    "realtest_session_high",  # an hourly run's saved by day: the highest profit within each day
    "realtest_prior_profit",  # a date window's: what a run that does not compound had earned before it
)
# How a strategy row's percentages are measured (engine/results.py): the money it sizes its trades from grown at its
# returns, that money's start, and whether it is the account or the strategy's own allocation.
PERCENT_KEYS = ("equity_curve_percent", "percent_start", "percent_base")


def bar_returns(profit: Any, money: Any) -> np.ndarray:
    """Each bar's profit over the money at work: 0 when neither was there, and NaN (not available) from the first bar
    that earns or loses on money that is not above zero."""
    profit, money = np.asarray(profit, dtype=float), np.asarray(money, dtype=float)
    idle = np.where((money == 0.0) & (profit == 0.0), 0.0, np.nan)
    returns = np.divide(profit, money, out=idle, where=money > 0.0)
    return np.where(np.cumsum(np.isnan(returns)) > 0, np.nan, returns)


def start_money(row: Dict[str, Any]) -> float:
    """What a script row's percentages start from. A row that does not compound measures every profit on it: the money
    its trades are sized from, so a fixed ``Allocation`` when it has one."""
    fixed = None if row["realtest_compounded"] else row.get("percent_start")
    return float(row["realtest_start_equity"] if fixed is None else fixed)


def recorded_returns(row: Dict[str, Any]) -> np.ndarray:
    """A script row's bar returns as ``total_return`` takes them: on its allocations when it compounds, else on its
    ``start_money``, as its annual return."""
    profit = row["realtest_period_profit"]
    return bar_returns(profit, row["realtest_period_allocation"] if row["realtest_compounded"]
                       else np.full(len(profit), start_money(row)))


def total_return(returns: Any, compounded: bool) -> float:
    """The return of several bars: compounded, or added up. NaN when one of them is not available."""
    returns = np.asarray(returns, dtype=float)
    return float(np.prod(1.0 + returns) - 1.0 if compounded else np.sum(returns))


def bar_table(row: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """``MetricsCalculator.table`` of a result row for every bar it holds; an hourly row's metrics read daily closes."""
    return MetricsCalculator({**row, "is_intraday": False}).table()


def calendar_dates(values: Any) -> pd.DatetimeIndex:
    """Dates of a result's rows: engine session labels (YYYYMMDD integers, as intraday runs report them) are calendar
    days, not nanoseconds since 1970; anything else goes to ``pd.to_datetime``."""
    from .intraday_aggregation import _engine_session_dates

    days = _engine_session_dates(list(values))
    return days if days is not None else pd.DatetimeIndex(pd.to_datetime(list(values)))


def daily_returns(row: Dict[str, Any]) -> pd.Series:
    """A result row's growth from day to day on the money its percentages are of, the first day's against its start; a
    deposit or a withdrawal is no return."""
    growth = MetricsCalculator(row).table()["growth"]
    growth = growth.groupby(growth.index.normalize()).last()
    return growth / growth.shift(1, fill_value=1.0) - 1.0


def stored_row(series: Dict[str, Any], key: str | None = None, start: float | None = None) -> Dict[str, Any]:
    """The result row behind a curve of a stored run (its account without a ``key``), from what the run saved: ``dates``,
    ``curves``, ``realtest_accounting`` and ``strategy_percent``. ``start``: the money before the first bar."""
    curves, rows = series.get("curves") or {}, series.get("strategy_percent") or {}
    book = next((name for name in ("Combined", "Portfolio") if name in curves), None)
    key = key or book
    kept = rows.get(key) or {}
    if key == book:  # a run's only strategy is its account row
        kept = {**(next(iter(rows.values())) if len(rows) == 1 else {}), **(series.get("realtest_accounting") or {})}
    curve = list(curves[key])
    return {**kept, "equity_curve": curve, "initial_capital": curve[0] if start is None else start,
            "final_equity": curve[-1], "bar_dates": [str(day)[:10] for day in series.get("dates") or []]}


#: Declared periods a year that count days, so bars longer than a day replace them.
YEAR_OF_DAYS = (252, 365)


def calendar_periods_per_year(bar_dates: Any, declared: Optional[int] = None,
                              session_labels: Any = None) -> int:
    """Periods per year of a run's returns: a declared basis other than a year's days (252, 365) as set; for bars longer
    than a day their own number, 52 weeks or 12 months; otherwise 365 for 24/7 data and 252 for the rest.

    24/7 means Saturdays and Sundays are each at least 10% of the days. One weekend day alone is
    not: CME and FX open on Sunday evening, Asian night sessions run into Saturday. Intraday
    results count their sessions (``session_labels``) when they have them."""
    fallback = int(declared or 252)
    if fallback not in YEAR_OF_DAYS or bar_dates is None or len(bar_dates) == 0:  # a basis the user set wins
        return fallback
    try:
        if session_labels is not None and len(session_labels) == len(bar_dates):
            from .intraday_aggregation import _engine_session_dates, _reporting_session_key
            labels = pd.Series(list(session_labels), dtype=object).unique()
            days = _engine_session_dates(labels)
            if days is None:
                days = pd.to_datetime([_reporting_session_key(label) for label in labels])
        else:
            # A stored ISO string's first ten characters are its local date, whatever its UTC offset.
            dates = [value[:10] for value in bar_dates] if isinstance(next(iter(bar_dates)), str) else bar_dates
            days = pd.DatetimeIndex(pd.to_datetime(dates)).normalize().unique()
    except (ValueError, TypeError):  # labels that are not dates have no calendar to read
        return fallback
    if len(days) >= 3 and (step := float(np.median(np.diff(np.sort(days.as_unit("s").asi8)))) / 86400) >= 6:
        return round(365.25 / step)
    if fallback != 252:
        return fallback
    weekend_days = min(np.count_nonzero(days.day_of_week == 5), np.count_nonzero(days.day_of_week == 6))
    return 365 if weekend_days and weekend_days >= 0.1 * len(days) else fallback


class MetricsCalculator:
    """
    Unified metrics calculator that handles all PhotonTest engine output formats
    
    Supports normalized result mappings from the current engine entry points.
    """
    
    def __init__(self, results: Dict[str, Any], risk_free_rate: float = 0.0,
                 periods_per_year: Optional[int] = None, *, _session_cache: _ReportSessionCache | None = None):
        """
        Initialize metrics calculator
        
        Args:
            results: Backtest results from any PhotonTest engine
            risk_free_rate: Annual risk-free rate (default 0.0)
            periods_per_year: Explicit annualization basis. When omitted, the data's own
                calendar decides (``calendar_periods_per_year``): 365 when it trades on
                weekends, else the result's ``trading_days_per_year`` (252 by default).
        """
        if periods_per_year is not None:
            resolved_periods_per_year = int(periods_per_year)
        elif _session_cache is not None:
            resolved_periods_per_year = _session_cache.periods_per_year(
                results.get("bar_dates"), results.get("trading_days_per_year"),
                results.get("session_labels"), calendar_periods_per_year,
            )
        else:
            resolved_periods_per_year = calendar_periods_per_year(
                results.get("bar_dates"), results.get("trading_days_per_year"), results.get("session_labels"),
            )
        # Auto-aggregate intraday results to daily for standard risk metrics
        if results.get("is_intraday") and "bar_dates" in results:
            from .intraday_aggregation import aggregate_results_to_daily
            results = aggregate_results_to_daily(results, _session_cache=_session_cache)
        self._session_cache = _session_cache
        self.results = results
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = resolved_periods_per_year

        # Normalize results to standard format
        self._normalize_results()
        
        # Calculate derived time series
        self._calculate_derived_series()
    
    def _normalize_results(self):
        """Normalize different engine outputs to standard format"""
        # Extract core data
        self.trades = closed_trades(self.results)
        self.equity_curve = np.array(self.results.get('equity_curve', []))
        self.initial_capital = self.results.get('initial_capital', 100000.0)
        self.final_equity = self.results.get('final_equity', self.initial_capital)
        self.net_profit = self.final_equity - self.initial_capital
        self.capital = self.initial_capital
        percent_curve = self.results.get('equity_curve_percent')
        self.has_percent_curve = percent_curve is not None and len(percent_curve) == len(self.equity_curve) > 0
        if self.has_percent_curve:  # the percentages' own base; dollars stay the strategy's
            self.equity_curve = np.asarray(percent_curve, dtype=float)
            self.initial_capital, self.final_equity = float(self.results['percent_start']), float(percent_curve[-1])
        
        # Handle different engine-specific fields
        self.strategy_name = self.results.get('strategy_name', 'Unknown')
        self.position_history = self.results.get('position_history', [])
        self.order_history = self.results.get('order_history', [])
        self.symbols_traded = self.results.get('symbols_traded', [])
        # Optional engine-emitted exposure series (fractions, aligned to equity_curve)
        self.gross_exposure_frac = self.results.get("gross_exposure_frac")
        self.net_exposure_frac = self.results.get("net_exposure_frac")
        self.long_exposure_frac = self.results.get("long_exposure_frac")
        self.short_exposure_frac = self.results.get("short_exposure_frac")
        
        # Validate data
        if len(self.equity_curve) == 0:
            self.equity_curve = np.array([self.initial_capital])
        
        self.periods = len(self.equity_curve)
        
    def _calculate_derived_series(self):
        """Calculate derived time series for metrics"""
        if self.results.get("realtest_compounded") is not None:
            profits = np.asarray(self.results["realtest_period_profit"], dtype=float)
            allocations = np.asarray(self.results["realtest_period_allocation"], dtype=float)
            start = start_money(self.results)
            self.returns = bar_returns(profits, allocations)
            self.growth = (np.cumprod(1.0 + self.returns) if self.compounded
                           else 1.0 + np.cumsum(recorded_returns(self.results)))
            self.net_pct = self.returns * 100.0
            dd_compounded = self.results.get("realtest_drawdown_compounded", self.results["realtest_compounded"])
            # An intraday session's highest within-session profit raises the drawdown peak, as the
            # RTS report does (realtest_execution._rts_stat_series; native intraday_reports/dd_probe).
            high = self.results.get("realtest_session_high")
            high = None if high is None else np.maximum(np.asarray(high, dtype=float), profits)
            if dd_compounded and self.results["realtest_compounded"]:
                equity = np.cumprod(1.0 + self.returns)
                marks = equity if high is None else np.maximum(
                    np.r_[1.0, equity[:-1]] * (1.0 + bar_returns(high, allocations)), equity)
                peak = np.maximum.accumulate(np.r_[1.0, marks])[1:]
                self.drawdown_pct = np.divide((equity - peak) * 100.0, peak,
                                              out=np.zeros_like(profits), where=peak != 0)
                self.max_dd_pct = float(np.min(self.drawdown_pct)) if len(profits) else 0.0
                self.exposure = self._calculate_exposure()
                return
            opening = start + float(self.results.get("realtest_prior_profit") or 0.0)
            equity = opening + np.cumsum(profits)
            marks = equity if high is None else np.r_[opening, equity[:-1]] + high
            peak = np.maximum.accumulate(np.r_[opening, marks])[1:]
            denominator = peak if dd_compounded else np.full(len(peak), start)
            self.drawdown_pct = np.divide((equity - peak) * 100.0, denominator,
                                          out=np.zeros_like(profits), where=denominator != 0)
            self.max_dd_pct = float(np.min(self.drawdown_pct)) if len(profits) else 0.0
            self.exposure = self._calculate_exposure()
            return
        self.growth = np.asarray(self.equity_curve, dtype=float) / (float(self.initial_capital) or 1.0)
        include_opening = bool(self.results.get("sample_returns_from_initial_capital"))
        if len(self.equity_curve) < 2 and not include_opening:
            self.returns = np.array([0.0])
            self.net_pct = np.array([0.0])
            self.drawdown_pct = np.array([0.0])
            self.max_dd_pct = 0.0
            self.exposure = self._calculate_exposure()
            return
        eq = np.asarray(self.equity_curve, dtype=float)
        # Calculate period returns (guard divide-by-zero)
        return_equity = eq
        if include_opening:
            return_equity = np.concatenate(([float(self.initial_capital)], eq))
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = np.diff(return_equity) / return_equity[:-1]
        if include_opening and float(self.initial_capital) == 0.0:
            rets = rets[1:]
        missing = np.nan if self.has_percent_curve else 0.0  # its base is gone from there on
        self.returns = np.nan_to_num(rets, nan=missing, posinf=0.0, neginf=0.0)
        # Net percentage returns (compatible with RealTest S.NetPct)
        self.net_pct = self.returns * 100.0
        # Calculate drawdowns (guard divide-by-zero)
        drawdown_equity = return_equity if include_opening else eq
        peak = np.maximum.accumulate(drawdown_equity)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = (drawdown_equity - peak) / peak * 100.0
        if include_opening:
            dd = dd[1:]
        self.drawdown_pct = np.nan_to_num(dd, nan=missing, posinf=0.0, neginf=0.0)
        self.max_dd_pct = float(np.min(self.drawdown_pct)) if len(self.drawdown_pct) else 0.0
        
        # Calculate exposure (simplified - can be enhanced)
        self.exposure = self._calculate_exposure()
        
    def table(self) -> Optional[pd.DataFrame]:
        """The row by day (or bar), as every screen shows it: ``equity`` in money; ``return``, ``growth`` of 1 and
        ``drawdown_pct`` on the money its percentages are of, where a deposit or a withdrawal is no gain or loss. The
        returns of a row that does not compound add up. Rows without a date for every value are numbered. None: no curve."""
        money = self.results.get("equity_curve")
        if money is None or not len(money):
            return None
        size = len(money)
        dates = next((d for key in ("realtest_period_dates", "daily_dates", "bar_dates")
                      if (d := self.results.get(key)) is not None and len(d) == size), None)
        returns = (recorded_returns(self.results) if self.results.get("realtest_compounded") is not None
                   # the first bar's is against the start; a window's returns hold it already
                   else np.r_[self.growth[0] - 1.0, self.returns[len(self.returns) + 1 - size:]])
        return pd.DataFrame({"equity": np.asarray(money, dtype=float), "return": returns, "growth": self.growth,
                             "drawdown_pct": self.drawdown_pct}, index=None if dates is None else calendar_dates(dates))

    @property
    def compounded(self) -> bool:
        """Whether the row's returns compound; a script with ``Compounded: False`` adds them up."""
        return self.results.get("realtest_compounded") is not False

    def _calculate_exposure(self) -> np.ndarray:
        """Calculate gross exposure fraction series (0..1 typical).

        Preferred: engine-emitted `gross_exposure_frac` aligned to equity_curve.
        Fallback: approximate from (a) trade bar indices, or (b) position counts
        with per-position weight implied by strategy config (`qty_type/quantity`
        or `max_positions`).
        """
        n = len(self.equity_curve)
        if n == 0:
            return np.asarray([], dtype=float)
        bars = self.results.get("gross_exposure_frac_bars")
        if isinstance(bars, (list, tuple, np.ndarray)) and len(bars):
            return np.nan_to_num(np.asarray(bars, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        eng = self.gross_exposure_frac
        if isinstance(eng, (list, tuple, np.ndarray)) and len(eng) == n:
            arr = np.asarray(eng, dtype=float)
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if self.trades and n >= 2:
            exp = self._exposure_from_trades(n)
            if exp is not None:
                return exp
        if self.position_history is not None and len(self.position_history) == n:
            counts = np.asarray(list(self.position_history), dtype=float)
            per_pos = self._estimate_per_position_weight()
            exp = counts * per_pos
            exp = np.nan_to_num(exp, nan=0.0, posinf=0.0, neginf=0.0)
            return np.clip(exp, 0.0, 1.0).astype(float)
        return np.zeros(n, dtype=float)
    
    def _exposure_from_trades(self, n: int) -> Optional[np.ndarray]:
        """Build per-bar exposure fraction from individual trades with bar indices.

        Each trade contributes ``abs(shares) × entry_price`` to notional exposure
        on each bar it is active. The result is normalized by `equity_curve` so
        values are fractions (1.0 = 100% of equity).
        """
        entries = []
        for t in self.trades:
            ed = t.get("entry_bar_idx", t.get("entry_date_idx", t.get("entry_date")))
            xd = t.get("exit_bar_idx", t.get("exit_date_idx", t.get("exit_date")))
            sh = t.get("shares", 0)
            ep = t.get("entry_price", t.get("fill_price", 0))
            try:
                ei = int(ed)
                xi = int(xd)
            except (TypeError, ValueError):
                return None
            try:
                pos_val = abs(float(sh)) * float(ep)
            except (TypeError, ValueError):
                continue
            entries.append((ei, xi, float(pos_val)))
        if not entries:
            return None
        exposure_dollar = np.zeros(n, dtype=float)
        for ei, xi, pv in entries:
            ei = max(0, ei)
            xi = min(int(xi), n - 1)
            if xi < 0 or ei >= n:
                continue
            exposure_dollar[ei:xi + 1] += pv
        eq = np.asarray(self.equity_curve, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = exposure_dollar / eq
        return np.nan_to_num(frac, nan=0.0, posinf=0.0, neginf=0.0).astype(float)
    
    def _estimate_per_position_weight(self) -> float:
        """Estimate per-position weight as a fraction of equity (0..1 typical)."""
        qty_type = self.results.get("qty_type", "")
        quantity = self.results.get("quantity", 0)
        if qty_type in ("percent", "fraction") and 0 < float(quantity) <= 1:
            return float(quantity)
        max_pos = self.results.get("max_positions", 0)
        if max_pos and int(max_pos) > 0:
            return 1.0 / float(max_pos)
        # Last resort: assume roughly 20% per position (only used if we have counts but no config).
        return 0.2
        
    
    def calculate_all(self) -> Dict[str, Any]:
        """Calculate all available metrics"""
        from .basic_metrics import BasicMetrics
        from .risk_metrics import RiskMetrics  
        from .trade_metrics import TradeMetrics
        from .advanced_metrics import AdvancedMetrics
        
        metrics = {}
        
        # Basic performance metrics
        basic = BasicMetrics(self)
        metrics.update(basic.calculate())
        
        # Risk metrics
        risk = RiskMetrics(self)
        metrics.update(risk.calculate())
        
        # Trade statistics  
        trade = TradeMetrics(self)
        metrics.update(trade.calculate())
        
        # Advanced metrics
        advanced = AdvancedMetrics(self)
        metrics.update(advanced.calculate())
        
        return metrics
    
    def get_trade_data(self) -> pd.DataFrame:
        """Convert trades to DataFrame for analysis"""
        if not self.trades:
            return pd.DataFrame()
            
        df = pd.DataFrame(self.trades)
        
        # Standardize column names across different engines
        if 'pnl' in df.columns:
            df['net_pct'] = df['pnl'] / self.initial_capital * 100
        elif 'profit' in df.columns:
            df['net_pct'] = df['profit'] / self.initial_capital * 100
        
        # Calculate trade percentage returns
        if 'pnl' in df.columns and 'entry_price' in df.columns and 'shares' in df.columns:
            cap = (df['entry_value'].astype(float) if 'entry_value' in df.columns
                   else df['entry_price'].astype(float).abs() * df['shares'].astype(float).abs()).to_numpy()
            pnl = df['pnl'].astype(float).to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                pct = pnl / cap * 100.0
            df['trade_pct'] = np.nan_to_num(pct, nan=0.0, posinf=0.0, neginf=0.0)
            
        return df
    
    def get_equity_series(self) -> pd.Series:
        """Get equity curve as pandas Series"""
        return pd.Series(self.equity_curve)
    
    def get_returns_series(self) -> pd.Series:
        """Get returns as pandas Series"""
        return pd.Series(self.returns)
    
    def get_drawdown_series(self) -> pd.Series:
        """Get drawdown series as pandas Series"""
        return pd.Series(self.drawdown_pct)
