"""Canonical indicator catalog: the reference content behind indicator discovery UIs.

This is the *content* layer — descriptions, syntax, parameters, worked examples and
return types for every DSL indicator. It deliberately imports no UI framework so that
any surface (PhotonDesk's HTTP API, the legacy NiceGUI browser, docs tooling) renders
the same catalog rather than maintaining its own thinner copy.

`tests/test_indicator_catalog.py` asserts every catalogued name actually resolves in the
DSL, so the catalog cannot drift into describing indicators that do not exist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

@dataclass
class IndicatorInfo:
    """Information about an indicator."""
    name: str
    category: str
    description: str
    syntax: str
    parameters: List[str]
    example: str
    returns: str = "numeric"

# Comprehensive indicator catalog
INDICATOR_CATALOG: List[IndicatorInfo] = [
    # Moving Averages
    IndicatorInfo("MA", "Moving Averages", "Simple Moving Average", "MA(period) or MA(series, period)", ["period: lookback period (e.g., 20)"], "MA(20) or ma_20", "numeric"),
    IndicatorInfo("EMA", "Moving Averages", "Exponential Moving Average - gives more weight to recent prices", "EMA(period) or EMA(series, period)", ["period: lookback period"], "EMA(12)", "numeric"),
    IndicatorInfo("RMA", "Moving Averages", "Wilder moving average using recursive smoothing", "RMA(period) or RMA(series, period)", ["period: smoothing period"], "RMA(14)", "numeric"),
    IndicatorInfo("SMA", "Moving Averages", "Simple Moving Average (alias for MA)", "SMA(period)", ["period: lookback period"], "SMA(50)", "numeric"),
    IndicatorInfo("WMA", "Moving Averages", "Weighted Moving Average - linear weighting", "WMA(period)", ["period: lookback period"], "WMA(20)", "numeric"),
    IndicatorInfo("DEMA", "Moving Averages", "Double Exponential Moving Average - reduced lag", "DEMA(period)", ["period: lookback period"], "DEMA(20)", "numeric"),
    IndicatorInfo("TEMA", "Moving Averages", "Triple Exponential Moving Average - even less lag", "TEMA(period)", ["period: lookback period"], "TEMA(20)", "numeric"),
    IndicatorInfo("VWMA", "Moving Averages", "Volume-Weighted Moving Average", "VWMA(period)", ["period: lookback period"], "VWMA(20)", "numeric"),
    IndicatorInfo("HMA", "Moving Averages", "Hull Moving Average - reduced lag smoothing", "HMA(period) or HMA(series, period)", ["period: lookback period"], "HMA(20)", "numeric"),
    IndicatorInfo("KAMA", "Moving Averages", "Kaufman Adaptive Moving Average", "KAMA(period) or KAMA(series, period)", ["period: lookback period"], "KAMA(20)", "numeric"),
    IndicatorInfo("AEMA", "Moving Averages", "Adaptive Exponential Moving Average", "AEMA(period) or AEMA(series, period)", ["period: lookback period"], "AEMA(20)", "numeric"),
    IndicatorInfo("ZLEMA", "Moving Averages", "Zero-Lag Exponential Moving Average", "ZLEMA(period) or ZLEMA(series, period)", ["period: lookback period"], "ZLEMA(20)", "numeric"),
    
    # Oscillators
    IndicatorInfo("RSI", "Oscillators", "Relative Strength Index - momentum oscillator (0-100)", "RSI(period)", ["period: lookback (default 14)"], "RSI(14) < 30", "numeric (0-100)"),
    IndicatorInfo("RSIF", "Oscillators", "RealTest RsiF alias for RSI over any expression series", "RSIF(period) or RSIF(series, period)", ["period: lookback (default 14)", "series: optional data series formula"], "RSIF(C - O, 14)", "numeric (0-100)"),
    IndicatorInfo("RRSI", "Oscillators", "Reverse RSI target price using Wilder RSI state over close", "RRSI(period, target)", ["period: RSI lookback", "target: desired RSI level (0-100)"], "RRSI(2, 50)", "numeric (price)"),
    IndicatorInfo("STOC", "Oscillators", "Stochastic Oscillator - %K line", "STOC(period, smooth)", ["period: lookback", "smooth: smoothing period"], "STOC(14, 3) < 20", "numeric (0-100)"),
    IndicatorInfo("STOCHRSI", "Oscillators", "Stochastic RSI", "STOCHRSI(length, rsi_length, k[, d])", ["length: stochastic length", "rsi_length: RSI period", "k: fast smoothing", "d: optional slow smoothing"], "STOCHRSI(14, 14, 3)", "numeric"),
    IndicatorInfo("CCI", "Oscillators", "Commodity Channel Index", "CCI(period)", ["period: lookback period"], "CCI(20) < -100", "numeric"),
    IndicatorInfo("ROC", "Oscillators", "Rate of Change - price momentum", "ROC(period)", ["period: lookback period"], "ROC(10) > 0", "numeric (%)"),
    IndicatorInfo("MFI", "Oscillators", "Money Flow Index - volume-weighted momentum", "MFI(period)", ["period: lookback period"], "MFI(14) > 50", "numeric (0-100)"),
    IndicatorInfo("WILLR", "Oscillators", "Williams %R oscillator", "WILLR(period)", ["period: lookback period"], "WILLR(14) < -80", "numeric (-100 to 0)"),
    IndicatorInfo("CMO", "Oscillators", "Chande Momentum Oscillator", "CMO(period)", ["period: lookback period"], "CMO(14) > 0", "numeric (-100 to 100)"),
    IndicatorInfo("TSI", "Oscillators", "True Strength Index", "TSI(slow, fast[, signal])", ["slow: long smoothing period", "fast: short smoothing period", "signal: optional signal smoothing"], "TSI(25, 13) > 0", "numeric"),
    IndicatorInfo("TRIX", "Oscillators", "Triple EMA rate of change", "TRIX(length[, signal])", ["length: triple EMA period", "signal: optional signal smoothing"], "TRIX(15) > 0", "numeric"),
    IndicatorInfo("PPO", "Oscillators", "Percentage Price Oscillator", "PPO(fast, slow[, signal])", ["fast: fast EMA period", "slow: slow EMA period", "signal: optional signal smoothing"], "PPO(12, 26) > 0", "numeric (%)"),
    IndicatorInfo("UO", "Oscillators", "Ultimate Oscillator", "UO(fast, medium, slow)", ["fast: short lookback", "medium: medium lookback", "slow: long lookback"], "UO(7, 14, 28) > 50", "numeric (0-100)"),
    IndicatorInfo("CRSI", "Oscillators", "Connors RSI composite oscillator", "CRSI(rsi_len, streak_len, rank_len)", ["rsi_len: RSI period", "streak_len: streak RSI period", "rank_len: rank lookback"], "CRSI(3, 2, 20)", "numeric (0-100)"),
    
    # Trend Indicators
    IndicatorInfo("ADX", "Trend", "Average Directional Index - trend strength (0-100)", "ADX(period)", ["period: lookback (default 14)"], "ADX(14) > 25", "numeric (0-100)"),
    IndicatorInfo("PDI", "Trend", "Plus Directional Indicator (+DI)", "PDI(period)", ["period: lookback period"], "PDI(14) > MDI(14)", "numeric"),
    IndicatorInfo("MDI", "Trend", "Minus Directional Indicator (-DI)", "MDI(period)", ["period: lookback period"], "MDI(14) < PDI(14)", "numeric"),
    IndicatorInfo("MACD", "Trend", "MACD Line (fast EMA - slow EMA)", "MACD(fast, slow)", ["fast: fast EMA period", "slow: slow EMA period"], "MACD(12, 26) > 0", "numeric"),
    IndicatorInfo("MACDS", "Trend", "MACD Signal Line", "MACDS(fast, slow, signal)", ["fast, slow, signal periods"], "MACD(12, 26) > MACDS(12, 26, 9)", "numeric"),
    IndicatorInfo("MACDH", "Trend", "MACD Histogram", "MACDH(fast, slow, signal)", ["fast, slow, signal periods"], "MACDH(12, 26, 9) > 0", "numeric"),
    IndicatorInfo("SuperTrend", "Trend", "ATR-based trend-following stop/bias line", "SuperTrend(period, multiplier)", ["period: ATR lookback", "multiplier: ATR multiple"], "C > SuperTrend(7, 3)", "numeric"),
    IndicatorInfo("SAR", "Trend", "Parabolic SAR", "SAR(acceleration, max_acceleration)", ["acceleration: initial step", "max_acceleration: step cap"], "C > SAR(0.02, 0.2)", "numeric"),
    
    # Volatility
    IndicatorInfo("ATR", "Volatility", "Average True Range - volatility measure", "ATR(period)", ["period: lookback (default 14)"], "C - ATR(14) * 2", "numeric"),
    IndicatorInfo("TR", "Volatility", "True Range for the current bar", "TR()", [], "TR() > 0", "numeric"),
    IndicatorInfo("TrueRange", "Volatility", "Alias for True Range", "TrueRange()", [], "TrueRange() > 0", "numeric"),
    IndicatorInfo("BBTOP", "Volatility", "Bollinger Band Upper", "BBTOP(period, mult)", ["period: MA period", "mult: std dev multiplier"], "C > BBTOP(20, 2)", "numeric"),
    IndicatorInfo("BBMID", "Volatility", "Bollinger Band Middle (MA)", "BBMID(period)", ["period: MA period"], "C > BBMID(20)", "numeric"),
    IndicatorInfo("BBBOT", "Volatility", "Bollinger Band Lower", "BBBOT(period, mult)", ["period: MA period", "mult: std dev multiplier"], "C < BBBOT(20, 2)", "numeric"),
    IndicatorInfo("BBPct", "Volatility", "Bollinger %B - position within bands (0-1)", "BBPct(period, mult)", ["period, mult"], "BBPct(20, 2) < 0.2", "numeric (0-1)"),
    IndicatorInfo("BBWidth", "Volatility", "Bollinger Band Width - volatility measure", "BBWidth(period, mult)", ["period, mult"], "BBWidth(20, 2) < 0.1", "numeric"),
    IndicatorInfo("StdDev", "Volatility", "Standard Deviation", "StdDev(series, period)", ["series: data series", "period: lookback"], "StdDev(C, 20)", "numeric"),
    IndicatorInfo("Variance", "Volatility", "Rolling population variance", "Variance(series, period)", ["series: data series", "period: lookback"], "Variance(C, 20) >= 0", "numeric"),
    IndicatorInfo("ESD", "Volatility", "Exponential standard deviation using EMA smoothing", "ESD(series, period)", ["series: data series", "period: smoothing count"], "ESD(C, 20) >= 0", "numeric"),
    IndicatorInfo("AESD", "Volatility", "Adaptive exponential standard deviation using a bar-by-bar count factor", "AESD(series, factor)", ["series: data series", "factor: adaptive bar-count formula"], "AESD(C - O, 20)", "numeric"),
    IndicatorInfo("ChaikinVol", "Volatility", "Percent change in the EMA of the high-low range over the same lookback", "ChaikinVol(period)", ["period: EMA and change lookback"], "ChaikinVol(10) > 0", "numeric (%)"),
    IndicatorInfo("BBTrend", "Volatility", "Trend-strength Bollinger comparison across two lookbacks", "BBTrend(len1, len2, mult)", ["len1: primary lookback", "len2: comparison lookback", "mult: band multiplier"], "BBTrend(20, 50, 2) > 0", "numeric"),
    IndicatorInfo("BBTopF", "Volatility", "Bollinger upper band over any expression series", "BBTopF(series, len, mult)", ["series: data series formula", "len: lookback period", "mult: standard deviation multiplier"], "BBTopF(C - O, 20, 2)", "numeric"),
    IndicatorInfo("BBBotF", "Volatility", "Bollinger lower band over any expression series", "BBBotF(series, len, mult)", ["series: data series formula", "len: lookback period", "mult: standard deviation multiplier"], "BBBotF(C - O, 20, 2)", "numeric"),
    IndicatorInfo("BBPctF", "Volatility", "Bollinger %B over any expression series", "BBPctF(series, len, mult)", ["series: data series formula", "len: lookback period", "mult: standard deviation multiplier"], "BBPctF(C - O, 20, 2)", "numeric"),
    IndicatorInfo("BBWidthF", "Volatility", "Bollinger band width over any expression series", "BBWidthF(series, len, mult)", ["series: data series formula", "len: lookback period", "mult: standard deviation multiplier"], "BBWidthF(C - O, 20, 2)", "numeric"),
    IndicatorInfo("BBTrendF", "Volatility", "Bollinger trend comparison over any expression series", "BBTrendF(series, len1, len2, mult)", ["series: data series formula", "len1: primary lookback", "len2: comparison lookback", "mult: band multiplier"], "BBTrendF(C - O, 20, 50, 2)", "numeric"),
    IndicatorInfo("NATR", "Volatility", "Normalized ATR as a percentage of price", "NATR(period)", ["period: lookback period"], "NATR(14) > 1", "numeric (%)"),
    IndicatorInfo("HVOL", "Volatility", "Annualized historical volatility of log returns", "HVOL(period)", ["period: log-return lookback"], "HVOL(20) > 20", "numeric (%)"),
    IndicatorInfo("KCTOP", "Volatility", "Keltner Channel upper band", "KCTOP(period, multiplier)", ["period: EMA/ATR lookback", "multiplier: ATR multiple"], "C > KCTOP(20, 2)", "numeric"),
    IndicatorInfo("KCBOT", "Volatility", "Keltner Channel lower band", "KCBOT(period, multiplier)", ["period: EMA/ATR lookback", "multiplier: ATR multiple"], "C < KCBOT(20, 2)", "numeric"),
    IndicatorInfo("KCMID", "Volatility", "Keltner Channel middle band", "KCMID(period, multiplier)", ["period: EMA/ATR lookback", "multiplier: ATR multiple"], "C > KCMID(20, 2)", "numeric"),
    IndicatorInfo("DCTOP", "Volatility", "Donchian Channel upper band", "DCTOP(period)", ["period: lookback period"], "C >= DCTOP(20)", "numeric"),
    IndicatorInfo("DCBOT", "Volatility", "Donchian Channel lower band", "DCBOT(period)", ["period: lookback period"], "C <= DCBOT(20)", "numeric"),
    IndicatorInfo("DCMID", "Volatility", "Donchian Channel middle band", "DCMID(period)", ["period: lookback period"], "C > DCMID(20)", "numeric"),
    
    # Price Functions
    IndicatorInfo("Highest", "Price", "Highest value in period", "Highest(series, period)", ["series: H, L, C, etc.", "period: lookback"], "C > Highest(H, 20)[1]", "numeric"),
    IndicatorInfo("HighestBars", "Price", "Bars since the most recent highest value", "HighestBars(period) or HighestBars(series, period)", ["period: lookback or series + lookback"], "HighestBars(H, 20) <= 3", "numeric"),
    IndicatorInfo("Lowest", "Price", "Lowest value in period", "Lowest(series, period)", ["series: H, L, C, etc.", "period: lookback"], "C < Lowest(L, 20)[1]", "numeric"),
    IndicatorInfo("LowestBars", "Price", "Bars since the most recent lowest value", "LowestBars(period) or LowestBars(series, period)", ["period: lookback or series + lookback"], "LowestBars(L, 20) <= 3", "numeric"),
    IndicatorInfo("Sum", "Price", "Rolling sum", "Sum(series, period)", ["series: data series", "period: lookback"], "Sum(V, 20)", "numeric"),
    IndicatorInfo("Median", "Price", "Rolling median", "Median(series, period)", ["series: data series", "period: lookback"], "Median(C, 20)", "numeric"),
    IndicatorInfo("ADL", "Price", "Accumulation/Distribution Line", "ADL()", [], "ADL() > ADL()[1]", "numeric"),
    IndicatorInfo("CMF", "Price", "Chaikin Money Flow", "CMF(period)", ["period: lookback period"], "CMF(20) > 0", "numeric"),
    IndicatorInfo("PVT", "Price", "Price-Volume Trend cumulative flow", "PVT()", [], "PVT() > PVT()[1]", "numeric"),
    IndicatorInfo("EOM", "Price", "Ease of Movement", "EOM(period)", ["period: lookback period"], "EOM(14) > 0", "numeric"),
    IndicatorInfo("VO", "Price", "Volume Oscillator using fast and slow volume averages", "VO(fast, slow)", ["fast: fast volume period", "slow: slow volume period"], "VO(12, 26) > 0", "numeric (%)"),
    IndicatorInfo("ChaikinOsc", "Price", "Chaikin Oscillator based on accumulation/distribution flow", "ChaikinOsc(fast, slow)", ["fast: fast EMA period", "slow: slow EMA period"], "ChaikinOsc(3, 10) > 0", "numeric"),
    IndicatorInfo("KER", "Price", "Kaufman Efficiency Ratio over close", "KER(period) or KER(C, period)", ["period: lookback period", "series: optional close alias C"], "KER(10) > 0.3", "numeric (0-1)"),
    IndicatorInfo("ATHC", "Price", "All-time high close carried forward each bar", "ATHC()", [], "C >= ATHC()[1]", "numeric"),
    
    # Analysis Functions
    IndicatorInfo("Slope", "Analysis", "Linear regression slope - trend direction", "Slope(series, period)", ["series: data series", "period: lookback"], "Slope(C, 20) > 0", "numeric"),
    IndicatorInfo("LinReg", "Analysis", "Linear regression endpoint", "LinReg(series, period)", ["series: data series", "period: lookback"], "C > LinReg(C, 20)", "numeric"),
    IndicatorInfo("PercentRank", "Analysis", "Percentile rank (0-100)", "PercentRank(series, period)", ["series: data series", "period: lookback"], "PercentRank(C, 100) > 90", "numeric (0-100)"),
    IndicatorInfo("VolRank", "Analysis", "Percentile rank of current volume within a trailing window", "VolRank(period) or VolRank(V, period)", ["period: lookback", "series: optional volume alias V"], "VolRank(V, 50) > 80", "numeric (0-100)"),
    IndicatorInfo("RankN", "Analysis", "Nth ranked value in the lookback window", "RankN(rank, series, period)", ["rank: 1 = highest", "series: data series", "period: lookback"], "RankN(1, C, 10) > C", "numeric"),
    IndicatorInfo("MinN", "Analysis", "Nth smallest of provided values", "MinN(n, value1, value2, ...)", ["n: 1-based rank", "value1/value2: formulas"], "MinN(2, C, O, H)", "numeric"),
    IndicatorInfo("CDF", "Math", "Standard normal cumulative distribution function", "CDF(value)", ["value: formula"], "CDF(C - O) > 0.5", "numeric (0 to 1)"),
    IndicatorInfo("ICDF", "Math", "Standard normal inverse cumulative distribution function", "ICDF(value)", ["value: probability"], "ICDF(0.95) > 1", "numeric"),
    IndicatorInfo("SumSQ", "Analysis", "Rolling sum of squared values", "SumSQ(series, period)", ["series: data series", "period: lookback"], "SumSQ(C, 20) >= 0", "numeric"),
    IndicatorInfo("StdErr", "Analysis", "Regression standard error", "StdErr(series, period) or StdErr(series, x_series, period)", ["series: dependent series", "x_series: optional regression x values", "period: lookback"], "StdErr(C, O, 20) >= 0", "numeric"),
    IndicatorInfo("Kurtosis", "Analysis", "Rolling population excess kurtosis", "Kurtosis(series, period)", ["series: data series", "period: lookback"], "Kurtosis(C, 20) < 1", "numeric"),
    IndicatorInfo("Skewness", "Analysis", "Rolling skewness", "Skewness(series, period)", ["series: data series", "period: lookback"], "Skewness(C, 20) > 0", "numeric"),
    IndicatorInfo("PercentRankN", "Analysis", "Percentile threshold rank helper", "PercentRankN(percentile, series, period)", ["percentile: threshold", "series: data series", "period: lookback"], "PercentRankN(90, C, 10) > 0", "numeric"),
    IndicatorInfo("RSquared", "Analysis", "Rolling regression R-squared", "RSquared(series, period)", ["series: data series", "period: lookback"], "RSquared(C, 20) > 0.7", "numeric (0 to 1)"),
    IndicatorInfo("Correl", "Analysis", "Correlation coefficient", "Correl(series1, series2, period)", ["series1, series2: data series", "period: lookback"], "Correl(C, V, 20) > 0.5", "numeric (-1 to 1)"),
    IndicatorInfo("Spearman", "Analysis", "Spearman rank correlation", "Spearman(series1, series2, period)", ["series1, series2: data series", "period: lookback"], "Spearman(C, V, 20) > 0.5", "numeric (-1 to 1)"),
    IndicatorInfo("Beta", "Analysis", "Rolling regression beta", "Beta(series, benchmark, period)", ["series: dependent series", "benchmark: comparison series", "period: lookback"], "Beta(C, O, 20) > 1", "numeric"),
    
    # Logic Functions
    IndicatorInfo("Cross", "Logic", "Crossover detection - True when series1 crosses above series2", "Cross(series1, series2)", ["series1: crossing series", "series2: crossed series"], "Cross(C, MA(20))", "boolean"),
    IndicatorInfo("CountTrue", "Logic", "Count True occurrences in period", "CountTrue(condition, period)", ["condition: boolean expression", "period: lookback"], "CountTrue(C > C[1], 10) >= 7", "numeric"),
    IndicatorInfo("TrueInRow", "Logic", "Consecutive True count", "TrueInRow(condition, period)", ["condition: boolean expression", "period: max lookback"], "TrueInRow(C > C[1], 5) >= 3", "numeric"),
    IndicatorInfo("SinceTrue", "Logic", "Bars since condition was last true within a lookback window", "SinceTrue(condition, period)", ["condition: boolean expression", "period: lookback"], "SinceTrue(Cross(C, MA(20)), 10) < 5", "numeric"),
    IndicatorInfo("SinceHigh", "Logic", "Bars since the most recent highest value", "SinceHigh(period) or SinceHigh(series, period)", ["period: lookback period or series + lookback"], "SinceHigh(H, 20) < 3", "numeric"),
    IndicatorInfo("SinceLow", "Logic", "Bars since the most recent lowest value", "SinceLow(period) or SinceLow(series, period)", ["period: lookback period or series + lookback"], "SinceLow(L, 20) < 3", "numeric"),
    IndicatorInfo("If", "Logic", "Conditional expression", "If(cond, true_val, false_val)", ["cond: condition", "true_val, false_val: values"], "If(C > O, 1, -1)", "numeric"),
    
    # Math Functions
    IndicatorInfo("Abs", "Math", "Absolute value", "Abs(value)", ["value: numeric value"], "Abs(C - O)", "numeric"),
    IndicatorInfo("Min", "Math", "Minimum of two values", "Min(a, b)", ["a, b: values to compare"], "Min(H, H[1])", "numeric"),
    IndicatorInfo("Max", "Math", "Maximum of two values", "Max(a, b)", ["a, b: values to compare"], "Max(L, L[1])", "numeric"),
    IndicatorInfo("Log", "Math", "Natural logarithm", "Log(value)", ["value: positive number"], "Log(C/C[1])", "numeric"),
    IndicatorInfo("Sqrt", "Math", "Square root", "Sqrt(value)", ["value: non-negative number"], "Sqrt(V)", "numeric"),
    IndicatorInfo("Sign", "Math", "Sign of value (-1, 0, 1)", "Sign(value)", ["value: numeric value"], "Sign(C - O)", "numeric (-1, 0, 1)"),
    
    # Time Functions
    IndicatorInfo("DayOfWeek", "Time", "Day of week (0=Monday, 6=Sunday)", "DayOfWeek()", [], "DayOfWeek() != 4", "numeric (0-6)"),
    IndicatorInfo("Month", "Time", "Current month (1-12)", "Month()", [], "Month() >= 10", "numeric (1-12)"),
    IndicatorInfo("Year", "Time", "Current year", "Year()", [], "Year() >= 2020", "numeric"),
    IndicatorInfo("BarNum", "Time", "Current bar number (from start)", "BarNum()", [], "BarNum() > 50", "numeric"),
    IndicatorInfo("BarDate", "Time", "Current bar date", "BarDate()", [], "BarDate()", "date"),
    IndicatorInfo("PeriodSelected", "Time", "1 when the bar is inside the active analysis window", "PeriodSelected", [], "PeriodSelected == 1", "boolean-like"),
    IndicatorInfo("DateBars", "Time", "Scheduled total bars in the current session under the active timeframe/session contract", "DateBars", [], "DateBars >= 6", "numeric"),
    IndicatorInfo("BarsLeft", "Time", "Scheduled bars remaining in the current session after this bar", "BarsLeft", [], "BarsLeft <= 1", "numeric"),
    IndicatorInfo("EndOfWeek", "Time", "1 on the last trading bar of the week", "EndOfWeek", [], "EndOfWeek == 1", "boolean-like"),
    IndicatorInfo("EndOfYear", "Time", "1 on the last trading bar of the year", "EndOfYear", [], "EndOfYear == 1", "boolean-like"),
    IndicatorInfo("NthOfMonth", "Time", "1 on the nth trading day of the month", "NthOfMonth(n)", ["n: trading day number within the month"], "NthOfMonth(2) == 1", "boolean-like"),
]

# Group indicators by category
def get_indicators_by_category() -> Dict[str, List[IndicatorInfo]]:
    """Get indicators grouped by category."""
    categories = {}
    for ind in INDICATOR_CATALOG:
        if ind.category not in categories:
            categories[ind.category] = []
        categories[ind.category].append(ind)
    return categories
