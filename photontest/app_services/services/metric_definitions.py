"""Metric definitions with tooltips for the GUI."""
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class MetricDefinition:
    """Definition of a metric with tooltip info."""
    name: str
    label: str
    description: str
    formula: str = ""
    interpretation: str = ""
    format: str = "number"  # number, percent, currency, ratio
    good_direction: str = "higher"  # higher, lower, neutral
    warning_threshold: Optional[float] = None
    danger_threshold: Optional[float] = None
    version: int = 1
    unit: str = "ratio"
    display_scale: float = 1.0
    sample_dependency: str = "run"
    required_inputs: tuple[str, ...] = ()
    undefined_policy: str = "omit_with_state"


METRIC_DEFINITIONS_VERSION = "photontest.metrics.v2"


METRIC_DEFINITIONS: Dict[str, MetricDefinition] = {
    # Return Metrics
    "CAGR": MetricDefinition(
        name="CAGR",
        label="CAGR",
        description="Annualized return (the engine's ROR): compounded for one year or more; "
        "below one year, the simple total return divided by years",
        formula="(Final / Initial)^(1/Years) - 1 if Years >= 1, else (Final / Initial - 1) / Years",
        interpretation="> 0.15 excellent, > 0.10 good, < 0 losing money",
        format="percent",
        good_direction="higher",
        unit="fraction",
        display_scale=100.0,
    ),
    "TotalReturnPct": MetricDefinition(
        name="TotalReturnPct",
        label="Total Return",
        description="Net profit over the whole run as a percent of initial capital",
        formula="NetProfit / InitialCapital * 100",
        interpretation="Raw cumulative return in percent (12.5 means 12.5%), not annualized",
        format="percent",
        good_direction="higher",
        unit="percent",
    ),
    "Total Return": MetricDefinition(
        name="Total Return",
        label="Total Return",
        description="Total percentage gain/loss over the entire period",
        formula="(Final - Initial) / Initial",
        interpretation="Raw cumulative return, not annualized",
        format="percent",
        good_direction="higher",
    ),
    "Sharpe": MetricDefinition(
        name="Sharpe",
        label="Sharpe Ratio",
        description="Risk-adjusted return measuring excess return per unit of volatility",
        formula="(Return - RiskFreeRate) / StdDev(Returns)",
        interpretation="> 2 excellent, > 1 good, < 0.5 poor, < 0 losing money",
        format="ratio",
        good_direction="higher",
        warning_threshold=0.5,
        danger_threshold=0,
    ),
    "Sharpe Ratio": MetricDefinition(
        name="Sharpe Ratio",
        label="Sharpe Ratio",
        description="Risk-adjusted return measuring excess return per unit of volatility",
        formula="(Return - RiskFreeRate) / StdDev(Returns)",
        interpretation="> 2 excellent, > 1 good, < 0.5 poor, < 0 losing money",
        format="ratio",
        good_direction="higher",
    ),
    "Sortino": MetricDefinition(
        name="Sortino",
        label="Sortino Ratio",
        description="Like Sharpe but only penalizes downside volatility",
        formula="(Return - RiskFreeRate) / DownsideStdDev",
        interpretation="Higher is better; ignores upside volatility",
        format="ratio",
        good_direction="higher",
    ),
    "Calmar": MetricDefinition(
        name="Calmar",
        label="Calmar Ratio",
        description="Annualized return relative to maximum drawdown (canonical alias: MAR)",
        formula="CAGR / |MaxDrawdown|",
        interpretation="> 3 excellent, > 1 good; measures pain-adjusted returns",
        format="ratio",
        good_direction="higher",
    ),
    "InformationRatio": MetricDefinition(
        name="InformationRatio", label="Information Ratio",
        description="Annualized active return divided by tracking error",
        formula="mean(strategy_return - benchmark_return) * sqrt(PPY) / tracking_error",
        format="ratio", required_inputs=("strategy_equity", "benchmark_equity"),
        sample_dependency="aligned_benchmark_run",
    ),
    "Alpha": MetricDefinition(
        name="Alpha", label="Alpha",
        description="Annualized intercept relative to an identified benchmark",
        format="percent", unit="fraction", display_scale=100.0,
        required_inputs=("strategy_equity", "benchmark_equity"),
        sample_dependency="aligned_benchmark_run",
    ),
    "Beta": MetricDefinition(
        name="Beta", label="Beta", description="Return sensitivity to an identified benchmark",
        format="ratio", required_inputs=("strategy_equity", "benchmark_equity"),
        sample_dependency="aligned_benchmark_run",
    ),
    "TreynorRatio": MetricDefinition(
        name="TreynorRatio", label="Treynor Ratio",
        description="Annualized excess return divided by benchmark beta",
        format="ratio", required_inputs=("strategy_equity", "benchmark_equity"),
        sample_dependency="aligned_benchmark_run",
    ),
    
    # Risk Metrics
    "MaxDD": MetricDefinition(
        name="MaxDD",
        label="Max Drawdown",
        description="Largest peak-to-trough decline in portfolio value, as a positive percent",
        formula="max(1 - Equity / Running Max) * 100",
        interpretation="> 20 concerning, > 30 severe (7.5 means a 7.5% drawdown); consider position sizing",
        format="percent",
        good_direction="lower",
        warning_threshold=20.0,
        danger_threshold=30.0,
        unit="percent",
    ),
    "Max Drawdown": MetricDefinition(
        name="Max Drawdown",
        label="Max Drawdown",
        description="Largest peak-to-trough decline in portfolio value",
        formula="min(Running Max - Current) / Running Max",
        interpretation="< -20% concerning, < -30% severe",
        format="percent",
        good_direction="lower",
    ),
    "Volatility": MetricDefinition(
        name="Volatility",
        label="Volatility",
        description="Annualized standard deviation of returns",
        formula="StdDev(Daily Returns) × √252",
        interpretation="Lower is smoother equity curve; 15-25% typical for stocks",
        format="percent",
        good_direction="lower",
        unit="percent",
    ),
    "Avg Drawdown": MetricDefinition(
        name="Avg Drawdown",
        label="Avg Drawdown",
        description="Average of all drawdowns during the period",
        interpretation="Typical underwater experience",
        format="percent",
        good_direction="lower",
    ),
    "Max DD Duration": MetricDefinition(
        name="Max DD Duration",
        label="Max DD Duration",
        description="Longest time spent in drawdown (days to recover)",
        interpretation="Longer durations test investor patience",
        format="number",
        good_direction="lower",
    ),
    
    # Trade Metrics
    "PctWins": MetricDefinition(
        name="PctWins",
        label="Win Rate",
        description="Share of closed trades that are profitable",
        formula="Winning Trades / Total Trades",
        interpretation="> 0.5 good, but depends on the average win/loss ratio",
        format="percent",
        good_direction="higher",
        unit="fraction",
        display_scale=100.0,
    ),
    "WinRate": MetricDefinition(
        name="WinRate",
        label="Win Rate",
        description="Percentage of trades that are profitable",
        formula="Winning Trades / Total Trades",
        interpretation="> 50% good, but depends on avg win/loss ratio",
        format="percent",
        good_direction="higher",
    ),
    "Win Rate": MetricDefinition(
        name="Win Rate",
        label="Win Rate",
        description="Percentage of trades that are profitable",
        formula="Winning Trades / Total Trades",
        interpretation="> 50% good, but depends on avg win/loss ratio",
        format="percent",
        good_direction="higher",
    ),
    "ProfitFactor": MetricDefinition(
        name="ProfitFactor",
        label="Profit Factor",
        description="Ratio of gross profits to gross losses",
        formula="Sum(Winning Trades) / |Sum(Losing Trades)|",
        interpretation="> 2 excellent, > 1.5 good, < 1 losing strategy",
        format="ratio",
        good_direction="higher",
        warning_threshold=1.2,
        danger_threshold=1.0,
    ),
    "Profit Factor": MetricDefinition(
        name="Profit Factor",
        label="Profit Factor",
        description="Ratio of gross profits to gross losses",
        formula="Sum(Winning Trades) / |Sum(Losing Trades)|",
        interpretation="> 2 excellent, > 1.5 good, < 1 losing strategy",
        format="ratio",
        good_direction="higher",
    ),
    "Trades": MetricDefinition(
        name="Trades",
        label="Trades",
        description="Number of closed account trades (tracker trades excluded)",
        interpretation="0 means the entry never fired; more trades = more statistical significance",
        format="number",
        good_direction="neutral",
        unit="count",
    ),
    "TotalTrades": MetricDefinition(
        name="TotalTrades",
        label="Total Trades",
        description="Number of completed round-trip trades",
        interpretation="More trades = more statistical significance",
        format="number",
        good_direction="neutral",
    ),
    "Total Trades": MetricDefinition(
        name="Total Trades",
        label="Total Trades",
        description="Number of completed round-trip trades",
        interpretation="More trades = more statistical significance",
        format="number",
        good_direction="neutral",
    ),
    "Avg Win": MetricDefinition(
        name="Avg Win",
        label="Avg Win",
        description="Average profit on winning trades",
        format="currency",
        good_direction="higher",
    ),
    "Avg Loss": MetricDefinition(
        name="Avg Loss",
        label="Avg Loss",
        description="Average loss on losing trades",
        format="currency",
        good_direction="lower",
    ),
    "Avg Bars Held": MetricDefinition(
        name="Avg Bars Held",
        label="Avg Bars Held",
        description="Average number of bars (days) a trade is held",
        interpretation="Shorter = more active; longer = more passive",
        format="number",
        good_direction="neutral",
    ),
    "Expectancy": MetricDefinition(
        name="Expectancy",
        label="Expectancy",
        description="Expected value per trade",
        formula="(WinRate × AvgWin) - (LossRate × AvgLoss)",
        interpretation="Positive = edge exists; multiply by trades for total expected P&L",
        format="currency",
        good_direction="higher",
    ),
    
    # Exposure Metrics
    "Avg Exposure": MetricDefinition(
        name="Avg Exposure",
        label="Avg Exposure",
        description="Average percentage of capital deployed",
        interpretation="Lower = less market risk; 100% = fully invested",
        format="percent",
        good_direction="neutral",
    ),
    "Max Exposure": MetricDefinition(
        name="Max Exposure",
        label="Max Exposure",
        description="Maximum percentage of capital deployed at once",
        interpretation="Watch for over-leverage",
        format="percent",
        good_direction="neutral",
    ),
    "Time in Market": MetricDefinition(
        name="Time in Market",
        label="Time in Market",
        description="Percentage of days with open positions",
        interpretation="Lower = more selective; higher = always invested",
        format="percent",
        good_direction="neutral",
    ),
}
