"""Ordered metric registry served to the PhotonDesk results tables.

The keys are the metric names the engine run path emits into ``run.metrics``
(``photontest_adapter.calculate_metrics_safe``). Descriptions come from the
engine's ``metric_definitions`` where it defines the key; units, polarity and
order are stated here because the engine definitions do not carry the stored
units (for example MaxDD is stored in percent points, CAGR as a fraction).

Units:
- ``money``: account currency.
- ``pct``: already a percent value (1.5 means 1.5%).
- ``fraction``: a decimal fraction shown as a percent (0.015 means 1.5%).
- ``ratio``: a plain number with two decimals.
- ``int``: a whole count.
- ``count``: a count with one decimal.
"""

from __future__ import annotations

from typing import Any

# key, label, group, unit, good_direction, fallback description
_ENTRIES: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("NetProfit", "Net Profit", "Return", "money", "higher", "Total profit in account currency."),
    ("TotalReturnPct", "Total Return", "Return", "pct", "higher", "Cumulative return over the period."),
    ("CAGR", "Per year", "Return", "fraction", "higher", "Compound annual growth rate."),
    ("ROR", "ROR", "Return", "fraction", "higher", "Annualized rate of return (RealTest ROR)."),
    ("Final Equity", "Account", "Return", "money", "higher", "Account value at the end of the period."),
    ("Initial Capital", "Initial Capital", "Return", "money", "neutral", "Account value at the start of the period."),
    ("Interest", "Interest", "Return", "money", "neutral", "Interest on cash no position used, part of the net profit. Only a run with IdleCash has it."),
    ("MaxDD", "Worst fall", "Risk", "pct", "lower", "Largest peak-to-trough decline, in percent."),
    ("MAR", "MAR", "Risk", "ratio", "higher", "ROR divided by MaxDD."),
    ("Calmar", "Calmar", "Risk", "ratio", "higher", "Annualized return divided by maximum drawdown (same as MAR)."),
    ("Sharpe", "Sharpe", "Risk", "ratio", "higher", "Annualized return per unit of volatility."),
    ("SharpeAboveInterest", "Sharpe above interest", "Risk", "ratio", "higher", "Sharpe of the returns above the rate idle cash earned. Only a run with IdleCash has it."),
    ("Sortino", "Sortino", "Risk", "ratio", "higher", "Like Sharpe, but only downside volatility counts."),
    ("Volatility", "Volatility", "Risk", "pct", "lower", "Annualized standard deviation of returns, in percent."),
    ("VaR99", "VaR 99%", "Risk", "fraction", "lower", "One-bar loss exceeded on the worst 1% of bars."),
    ("UlcerIndex", "Ulcer Index", "Risk", "ratio", "lower", "Depth and length of drawdowns combined."),
    ("RorToUlcerIndex", "ROR / Ulcer", "Risk", "ratio", "higher", "ROR divided by the Ulcer Index."),
    ("Skew", "Skew", "Risk", "ratio", "higher", "Skewness of bar returns."),
    ("KRatio", "K-Ratio", "Risk", "ratio", "higher", "Consistency of the equity slope (2013 definition)."),
    ("KRatio1996", "K-Ratio 1996", "Risk", "ratio", "higher", "K-Ratio, 1996 definition."),
    ("KRatio2003", "K-Ratio 2003", "Risk", "ratio", "higher", "K-Ratio, 2003 definition."),
    ("R2", "R²", "Risk", "ratio", "higher", "Fit of the log equity curve to a straight line."),
    ("BurkeRatio", "Burke", "Risk", "ratio", "higher", "Return divided by the root of summed squared drawdowns."),
    ("AvgExposure", "AvgExp", "Exposure", "pct", "neutral", "Average gross exposure, percent of equity."),
    ("MaxExposure", "MaxExp", "Exposure", "pct", "neutral", "Largest gross exposure, percent of equity."),
    ("Trades", "Trades", "Trade", "int", "neutral", "Number of closed trades."),
    ("Trades_per_year", "Trades/Yr", "Trade", "count", "neutral", "Closed trades per year."),
    ("PctWins", "Winners", "Trade", "fraction", "higher", "Share of trades that were profitable."),
    ("Expectancy", "Expectancy", "Trade", "pct", "higher", "Average trade result, percent of capital."),
    ("ProfitFactor", "Profit factor", "Trade", "ratio", "higher", "Gross profit divided by gross loss."),
    ("AvgWin", "AvgWin", "Trade", "pct", "higher", "Average winning trade, percent of capital."),
    ("AvgLoss", "AvgLoss", "Trade", "pct", "lower", "Average losing trade, percent of capital (positive)."),
    ("WinLen", "WinLen", "Trade", "count", "neutral", "Average bars held by winning trades."),
    ("LossLen", "LossLen", "Trade", "count", "neutral", "Average bars held by losing trades."),
    ("TharpSQN", "SQN", "Trade", "ratio", "higher", "Van Tharp System Quality Number."),
    ("MAE", "Worst point of a trade", "Trade", "pct", "lower", "The worst point of any single trade, percent of the starting money. Only a run that records best and worst points has it."),
    ("MFE", "Best point of a trade", "Trade", "pct", "higher", "The best point of any single trade, its exit included, percent of the starting money. Only a run that records best and worst points has it."),
    ("Periods", "Bars", "Trade", "int", "neutral", "Number of bars in the period."),
    ("ROR_1y", "ROR 1y", "Last year", "fraction", "higher", "ROR over the last year."),
    ("MaxDD_1y", "MaxDD 1y", "Last year", "pct", "lower", "MaxDD over the last year."),
    ("MAR_1y", "MAR 1y", "Last year", "ratio", "higher", "MAR over the last year."),
    ("Sharpe_1y", "Sharpe 1y", "Last year", "ratio", "higher", "Sharpe over the last year."),
    ("Sortino_1y", "Sortino 1y", "Last year", "ratio", "higher", "Sortino over the last year."),
    ("Volatility_1Y", "Volatility 1y", "Last year", "pct", "lower", "Volatility over the last year."),
    ("VaR99_1Y", "VaR 99% 1y", "Last year", "fraction", "lower", "VaR 99% over the last year."),
    ("RorToUlcerIndex_1y", "ROR / Ulcer 1y", "Last year", "ratio", "higher", "ROR / Ulcer over the last year."),
    ("AvgExposure_1y", "AvgExp 1y", "Last year", "pct", "neutral", "Average exposure over the last year."),
    ("Expectancy_1Y", "Expectancy 1y", "Last year", "pct", "higher", "Expectancy over the last year."),
)

GROUPS: tuple[str, ...] = ("Return", "Risk", "Exposure", "Trade", "Last year")


_RENAMED = {"CAGR", "MaxDD", "PctWins", "MAE", "MFE"}


def _engine_descriptions() -> dict[str, str]:
    try:
        from photontest.app_services.services.metric_definitions import METRIC_DEFINITIONS
    except Exception:  # photontest is optional in PhotonDesk
        return {}
    return {key: definition.description for key, definition in METRIC_DEFINITIONS.items()}


def metric_registry() -> dict[str, Any]:
    """Return the ordered registry payload for ``GET /api/metrics/registry``."""
    engine = _engine_descriptions()
    metrics = []
    for order, (key, label, group, unit, direction, description) in enumerate(_ENTRIES):
        metrics.append({
            "key": key,
            "label": label,
            "group": group,
            "unit": unit,
            "good_direction": direction,
            # A renamed key number still says its usual name.
            "description": f"{key}. {engine.get(key) or description}" if key in _RENAMED else engine.get(key) or description,
            "order": order,
        })
    return {"groups": list(GROUPS), "metrics": metrics}


REGISTRY_KEYS: frozenset[str] = frozenset(entry[0] for entry in _ENTRIES)
