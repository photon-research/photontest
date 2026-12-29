"""Metric catalog, metric formatting and the shared settings file location."""
from __future__ import annotations
from typing import Optional
import json
from pathlib import Path

# All available metrics from photontest MetricsCalculator
# Note: format types:
#   "pct_already" - value is already in percentage form (e.g. 15.5 means 15.5%)
#   "pct_decimal" - value is a decimal that needs *100 (e.g. 0.155 means 15.5%)
#   "ratio" - display as-is with 2 decimals
#   "int" - integer
#   "dollar" - currency format
ALL_METRICS = {
    # Basic Performance
    "CAGR": {"label": "CAGR", "category": "Performance", "format": "pct_decimal", "description": "Compound Annual Growth Rate"},
    "CAGR_AdjExposure": {"label": "CAGR/Exp", "category": "Performance", "format": "pct_decimal", "description": "CAGR adjusted by average exposure (CAGR / AvgExposure)"},
    "ROR": {"label": "ROR", "category": "Performance", "format": "pct_decimal", "description": "Rate of Return (annualized)"},
    "ROR_1y": {"label": "ROR 1Y", "category": "Performance", "format": "pct_decimal", "description": "1-year Rate of Return"},
    "TotalReturnPct": {"label": "Total Return", "category": "Performance", "format": "pct_already", "description": "Total return percentage"},
    "NetProfit": {"label": "Net Profit", "category": "Performance", "format": "dollar", "description": "Net profit in dollars"},
    "MAR": {"label": "MAR", "category": "Performance", "format": "ratio", "description": "Return / Max Drawdown"},
    "MAR_1y": {"label": "MAR 1Y", "category": "Performance", "format": "ratio", "description": "1-year MAR"},
    
    # Drawdown Metrics
    "MaxDD": {"label": "Max DD", "category": "Drawdown", "format": "pct_already", "description": "Maximum Drawdown"},
    "MaxDD_1y": {"label": "Max DD 1Y", "category": "Drawdown", "format": "pct_already", "description": "1-year Maximum Drawdown"},
    
    # Risk Metrics
    "Sharpe": {"label": "Sharpe", "category": "Risk", "format": "ratio", "description": "Sharpe Ratio"},
    "Sharpe_1y": {"label": "Sharpe 1Y", "category": "Risk", "format": "ratio", "description": "1-year Sharpe Ratio"},
    "Sortino": {"label": "Sortino", "category": "Risk", "format": "ratio", "description": "Sortino Ratio (downside deviation)"},
    "Sortino_1y": {"label": "Sortino 1Y", "category": "Risk", "format": "ratio", "description": "1-year Sortino Ratio"},
    "Calmar": {"label": "Calmar", "category": "Risk", "format": "ratio", "description": "CAGR / Max Drawdown (3Y)"},
    "Volatility": {"label": "Volatility", "category": "Risk", "format": "pct_already", "description": "Annualized Volatility"},
    "Volatility_1Y": {"label": "Volatility 1Y", "category": "Risk", "format": "pct_already", "description": "1-year Volatility"},
    "VaR99": {"label": "VaR 99%", "category": "Risk", "format": "pct_decimal", "description": "Value at Risk (99%)"},
    "VaR99_1Y": {"label": "VaR 99% 1Y", "category": "Risk", "format": "pct_decimal", "description": "1-year VaR (99%)"},
    "Skew": {"label": "Skewness", "category": "Risk", "format": "ratio", "description": "Return distribution skewness"},
    "UlcerIndex": {"label": "Ulcer Index", "category": "Risk", "format": "ratio", "description": "RMS of drawdowns"},
    "RorToUlcerIndex": {"label": "ROR/Ulcer", "category": "Risk", "format": "ratio", "description": "Return / Ulcer Index"},
    "RorToUlcerIndex_1y": {"label": "ROR/Ulcer 1Y", "category": "Risk", "format": "ratio", "description": "1-year ROR / Ulcer"},
    
    # Trade Metrics  
    "Trades": {"label": "Trades", "category": "Trades", "format": "int", "description": "Total number of trades"},
    "Trades_per_year": {"label": "Trades/Year", "category": "Trades", "format": "ratio", "description": "Average trades per year"},
    "PctWins": {"label": "Win Rate", "category": "Trades", "format": "pct_decimal", "description": "Percentage of winning trades"},
    "ProfitFactor": {"label": "Profit Factor", "category": "Trades", "format": "ratio", "description": "Gross Profit / Gross Loss"},
    "Expectancy": {"label": "Expectancy", "category": "Trades", "format": "pct_already", "description": "Average trade expectancy %"},
    "Expectancy_1Y": {"label": "Expectancy 1Y", "category": "Trades", "format": "pct_already", "description": "1-year Expectancy"},
    "AvgWin": {"label": "Avg Win", "category": "Trades", "format": "pct_already", "description": "Average winning trade %"},
    "AvgLoss": {"label": "Avg Loss", "category": "Trades", "format": "pct_already", "description": "Average losing trade %"},
    "AvgBarsHeld": {"label": "Avg Bars Held", "category": "Trades", "format": "ratio", "description": "Average trade duration in bars"},
    "Winners": {"label": "Winners", "category": "Trades", "format": "int", "description": "Number of winning trades"},
    "Losers": {"label": "Losers", "category": "Trades", "format": "int", "description": "Number of losing trades"},
    "TharpSQN": {"label": "Tharp SQN", "category": "Trades", "format": "ratio", "description": "System Quality Number"},
    "WinLen": {"label": "Win Bars", "category": "Trades", "format": "ratio", "description": "Avg winning trade length"},
    "LossLen": {"label": "Loss Bars", "category": "Trades", "format": "ratio", "description": "Avg losing trade length"},
    "MAE": {"label": "MAE", "category": "Trades", "format": "pct_already", "description": "Maximum Adverse Excursion"},
    "MFE": {"label": "MFE", "category": "Trades", "format": "pct_already", "description": "Maximum Favorable Excursion"},
    
    # Advanced Metrics
    "KRatio": {"label": "K-Ratio", "category": "Advanced", "format": "ratio", "description": "Equity curve consistency (2013)"},
    "KRatio1996": {"label": "K-Ratio 96", "category": "Advanced", "format": "ratio", "description": "K-Ratio (1996 version)"},
    "KRatio2003": {"label": "K-Ratio 03", "category": "Advanced", "format": "ratio", "description": "K-Ratio (2003 AmiBroker)"},
    "R2": {"label": "R²", "category": "Advanced", "format": "pct_decimal", "description": "Equity curve linearity"},
    "InformationRatio": {"label": "Info Ratio", "category": "Advanced", "format": "ratio", "description": "Excess return / tracking error"},
    "TreynorRatio": {"label": "Treynor", "category": "Advanced", "format": "ratio", "description": "Treynor Ratio"},
    "BurkeRatio": {"label": "Burke", "category": "Advanced", "format": "ratio", "description": "Return / sqrt(sum squared DD)"},
    
    # Exposure
    "AvgExposure": {"label": "Avg Exposure", "category": "Exposure", "format": "pct_already", "description": "Average market exposure"},
    "AvgExposure_1y": {"label": "Avg Exp 1Y", "category": "Exposure", "format": "pct_already", "description": "1-year avg exposure"},
    "MaxExposure": {"label": "Max Exposure", "category": "Exposure", "format": "pct_already", "description": "Maximum exposure"},

    # Other / metadata
    "Periods": {"label": "Periods", "category": "Other", "format": "int", "description": "Number of bars used in the calculation"},
    "Initial Capital": {"label": "Initial Capital", "category": "Other", "format": "dollar", "description": "Starting capital"},
    "Final Equity": {"label": "Final Equity", "category": "Other", "format": "dollar", "description": "Ending equity"},
    "Interest": {"label": "Interest", "category": "Other", "format": "dollar", "description": "Interest on idle cash, part of the net profit"},
    "SharpeAboveInterest": {"label": "Sharpe above interest", "category": "Risk", "format": "ratio", "description": "Sharpe of the returns above the IdleCash rate"},
}

METRIC_ALIASES = {
    "PctWins": ("Win Rate", "WinRate"),
    "ProfitFactor": ("Profit Factor",),
    "AvgWin": ("Avg Win",),
    "AvgLoss": ("Avg Loss",),
    "NetProfit": ("Total P&L",),
    "AvgBarsHeld": ("Avg Bars Held",),
    "MaxDD": ("Max Drawdown",),
}

_ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in METRIC_ALIASES.items()
    for alias in aliases
}


def resolve_metric_key(key: str) -> str:
    """Return the canonical metric key for a display alias or key."""
    return _ALIAS_TO_CANONICAL.get(key, key)


def normalize_metric_aliases(metrics: dict) -> dict:
    """Populate canonical metric keys and common GUI aliases in both directions."""
    out = dict(metrics or {})
    for canonical, aliases in METRIC_ALIASES.items():
        if canonical in out:
            value = out[canonical]
            for alias in aliases:
                out.setdefault(alias, value)
            continue
        for alias in aliases:
            if alias in out:
                out[canonical] = out[alias]
                break
    if "Winners" not in out and "WinCount" in out:
        out["Winners"] = out["WinCount"]
    if "Losers" not in out and "LossCount" in out:
        out["Losers"] = out["LossCount"]
    return out


def settings_path() -> Path:
    """The shared settings file (``PHOTONTEST_GUI_SETTINGS_PATH`` overrides it)."""
    import os

    override = os.environ.get("PHOTONTEST_GUI_SETTINGS_PATH")
    return Path(override) if override else Path.home() / ".photontest_gui" / "settings.json"


def load_default_data_setting() -> Optional[dict]:
    """The ``default_data`` setting from the shared settings file."""
    path = settings_path()
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("default_data")
    except (OSError, ValueError, AttributeError):
        return None
    return value or None


def get_metric_color_hint(key: str, value) -> str:
    """Return color hint for metric: 'positive', 'negative', or 'neutral'."""
    key = resolve_metric_key(key)
    if value is None or (isinstance(value, float) and (value != value)):
        return "neutral"
    
    # Metrics where negative/lower is expected/bad
    inverted_metrics = {"MaxDD", "MaxDD_1y", "VaR99", "VaR99_1Y", "AvgLoss", "LossLen", "UlcerIndex", "MAE"}
    
    if key in inverted_metrics:
        # For these, any non-zero value is considered negative (it's a cost/risk)
        if isinstance(value, (int, float)) and value != 0:
            return "negative"
        return "neutral"
    
    # Standard metrics - positive values are good
    if isinstance(value, (int, float)):
        if value > 0:
            return "positive"
        elif value < 0:
            return "negative"
    return "neutral"


def format_metric_value(key: str, value, settings: Optional[dict] = None) -> str:
    """Format a metric value for display based on its type."""
    key = resolve_metric_key(key)
    if value is None:
        return "-"
    
    # Handle special float values
    if isinstance(value, float):
        if value != value:  # NaN check
            return "-"
        if value == float('inf'):
            return "∞"
        if value == float('-inf'):
            return "-∞"
    
    meta = ALL_METRICS.get(key, {"format": "ratio"})
    fmt = meta.get("format", "ratio")
    
    try:
        if fmt == "pct_decimal":
            # Value is a decimal (e.g., 0.155 means 15.5%)
            if isinstance(value, (int, float)):
                return f"{value * 100:.2f}%"
            return str(value)
        elif fmt == "pct_already":
            # Value is already in percentage form (e.g., 15.5 means 15.5%)
            if isinstance(value, (int, float)):
                return f"{value:.2f}%"
            return str(value)
        elif fmt == "dollar":
            if isinstance(value, (int, float)):
                if abs(value) >= 1_000_000:
                    return f"${value/1_000_000:.2f}M"
                elif abs(value) >= 1_000:
                    return f"${value/1_000:.1f}K"
                return f"${value:,.0f}"
            return str(value)
        elif fmt == "int":
            return str(int(value)) if isinstance(value, (int, float)) else str(value)
        elif fmt == "ratio":
            if isinstance(value, (int, float)):
                return f"{value:.2f}"
            return str(value)
        else:
            return str(value)
    except Exception:
        return str(value)
