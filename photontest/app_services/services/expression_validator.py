"""Expression validation service for real-time syntax checking."""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Set
from enum import Enum

from photontest.dsl_field_contract import (
    canonical_runtime_identifier,
    get_allowed_runtime_identifiers,
    get_field_contract_reference,
    get_runtime_identifier_reference,
    normalize_field_name,
)
from photontest.dsl_special_forms import (
    classify_extern, get_special_form_reference, parse_special_form_expression, special_form_issues,
)
from photontest.expr_parser import ExpressionSyntaxError, parse_expression
from photontest.expr_ast import FuncCall, Variable, walk
from photontest.ta_namespace import (
    find_ta_field_ranges,
    split_top_level_args,
    ta_call_argument_error,
    ta_call_support_error,
    ta_indicator_exists,
)

class ErrorSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

@dataclass
class ValidationError:
    """Single validation error/warning."""
    message: str
    severity: ErrorSeverity
    start: int  # Character position start
    end: int    # Character position end
    suggestion: Optional[str] = None

@dataclass
class ValidationResult:
    """Result of expression validation."""
    valid: bool
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    detected_columns: Set[str] = field(default_factory=set)
    detected_indicators: Set[str] = field(default_factory=set)
    detected_functions: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ExternCallInfo:
    start: int
    end: int
    first_arg_start: int
    first_arg_end: int
    second_arg_start: int
    second_arg_end: int
    arg_count: int
    kind: str
    error: str | None = None

# Valid OHLCV columns
VALID_COLUMNS = {
    'O',
    'H',
    'L',
    'C',
    'V',
    'Open',
    'High',
    'Low',
    'Close',
    'Volume',
    'CanShort',
    'BorrowFee',
    'SsrActive',
    'HaltState',
    'LuldState',
    'SpreadBps',
}
COLUMN_ALIASES = {
    'open': 'O', 'high': 'H', 'low': 'L', 'close': 'C', 'volume': 'V',
    'OPEN': 'O', 'HIGH': 'H', 'LOW': 'L', 'CLOSE': 'C', 'VOLUME': 'V',
}

# Valid indicator patterns (name -> regex for parameters)
VALID_INDICATORS = {
    # Require digits when a suffix underscore is present (avoid accepting e.g. "rsi_")
    'ma': r'ma(?:_\d+)?',
    'ema': r'ema(?:_\d+)?',
    'rtema': r'rtema(?:_\d+)?',
    'rma': r'rma(?:_\d+)?',
    'sma': r'sma(?:_\d+)?',
    'rsi': r'rsi(?:_\d+)?',
    'atr': r'atr(?:_\d+)?',
    'roc': r'roc(?:_\d+)?',
    'adx': r'adx(?:_\d+)?',
    'cci': r'cci(?:_\d+)?',
    'pdi': r'pdi(?:_\d+)?',
    'mdi': r'mdi(?:_\d+)?',
    # Allow optional base suffix for highest/lowest (e.g., highest_H_50)
    'highest': r'highest(?:_[A-Za-z]+)?(?:_\d+)?',
    'lowest': r'lowest(?:_[A-Za-z]+)?(?:_\d+)?',
    # Allow optional extra numeric suffix for BB k parameter rewritten as underscores (e.g., bbtop_20_2)
    'bbtop': r'bb(top|upper)_?\d*(?:_[0-9_]+)?',
    'bbmid': r'bb(mid|middle)?_?\d*(?:_[0-9_]+)?',
    'bbbot': r'bb(bot|lower)_?\d*(?:_[0-9_]+)?',
    'bbpct': r'bbpct(?:_\d+)?',
    'bbwidth': r'bbwidth(?:_\d+)?',
    'variance': r'variance(?:_[A-Za-z]+)?(?:_\d+)?',
    'esd': r'esd(?:_[A-Za-z]+)?(?:_\d+)?',
    'bbtrend': r'bbtrend(?:_[0-9.]+){0,3}',
    'vwma': r'vwma(?:_\d+)?',
    'wma': r'wma(?:_\d+)?',
    'dema': r'dema(?:_\d+)?',
    'tema': r'tema(?:_\d+)?',
    'hma': r'hma(?:_\d+)?',
    'kama': r'kama(?:_\d+)?',
    'aema': r'aema(?:_\d+)?',
    'zlema': r'zlema(?:_\d+)?',
    'mfi': r'mfi(?:_\d+)?',
    'willr': r'willr(?:_\d+)?',
    'cmo': r'cmo(?:_\d+)?',
    'tsi': r'tsi(?:_\d+){0,3}',
    'trix': r'trix(?:_\d+){0,2}',
    'ppo': r'ppo(?:_\d+){0,3}',
    'uo': r'uo(?:_\d+){0,3}',
    'natr': r'natr(?:_\d+)?',
    'cmf': r'cmf(?:_\d+)?',
    'hvol': r'hvol(?:_\d+)?',
    'chaikinvol': r'chaikinvol(?:_\d+)?',
    'eom': r'eom(?:_\d+)?',
    'vo': r'vo(?:_\d+){0,2}',
    'chaikinosc': r'chaikinosc(?:_\d+){0,2}',
    'dctop': r'dctop(?:_\d+)?',
    'dcbot': r'dcbot(?:_\d+)?',
    'dcmid': r'dcmid(?:_\d+)?',
    'adl': r'adl',
    'pvt': r'pvt',
    'tr': r'(?:tr|truerange)',
    # Allow multi-arg forms rewritten with underscores (e.g., macd_12_26, stoc_14_3)
    'macd': r'macd(?:_\d+){0,2}',
    'macds': r'macds(?:_\d+){0,3}',
    'macdh': r'macdh(?:_\d+){0,3}',
    'stoc': r'stoc(?:_\d+){0,2}',
    'crsi': r'crsi(?:_\d+){0,3}',
    'stochrsi': r'stochrsi(?:_\d+){0,4}',
    'supertrend': r'supertrend(?:_[0-9.]+){0,2}',
    'sar': r'sar(?:_[0-9.]+){0,2}',
    'kctop': r'kctop(?:_[0-9.]+){0,2}',
    'kcbot': r'kcbot(?:_[0-9.]+){0,2}',
    'kcmid': r'kcmid(?:_[0-9.]+){0,2}',
    'obv': r'obv(?:_\d+)?',
    # Universe / sizing helpers
    'ma_volume': r'ma_volume(?:_\d+)?',
    'ma_dollar': r'ma_dollar(?:_\d+)?',
    'vol_rank': r'vol_rank(?:_\d+)?',
    # Derived helpers (computed by engine when dependencies are present)
    'volume_ratio': r'volume_ratio',
}

# Valid functions with their signatures (name -> (min_args, max_args, description))
VALID_FUNCTIONS = {
    'MA': (1, 2, "Moving Average - MA(period) or MA(series, period)"),
    'EMA': (1, 2, "Exponential MA - EMA(period) or EMA(series, period)"),
    'RTEMA': (1, 2, "RealTest-seeded EMA - internal imported-script form"),
    'RT_ASIN': (1, 1, "RealTest ArcSin in degrees"),
    'RT_ACOS': (1, 1, "RealTest ArcCos in degrees"),
    'RT_ATAN': (1, 1, "RealTest ArcTan in degrees"),
    'RMA': (1, 2, "Wilder RMA - RMA(period) or RMA(series, period)"),
    'SMA': (1, 2, "Simple MA - SMA(period) or SMA(series, period)"),
    'RSI': (1, 2, "Relative Strength Index - RSI(period) or RSI(series, period)"),
    'RSIF': (1, 2, "RealTest RsiF alias for RSI on an arbitrary series - RSIF(period) or RSIF(series, period)"),
    'RRSI': (2, 2, "Reverse RSI target price - RRSI(period, target)"),
    'ATR': (1, 1, "Average True Range - ATR(period)"),
    'ROC': (1, 2, "Rate of Change - ROC(period) or ROC(series, period)"),
    'ADX': (1, 1, "Average Directional Index - ADX(period)"),
    'CCI': (1, 2, "Commodity Channel Index - CCI(period) or CCI(series, period)"),
    'PDI': (1, 1, "Plus Directional Indicator - PDI(period)"),
    'MDI': (1, 1, "Minus Directional Indicator - MDI(period)"),
    'Highest': (2, 2, "Highest value - Highest(series, period)"),
    'Lowest': (2, 2, "Lowest value - Lowest(series, period)"),
    'HHV': (2, 2, "Highest High Value (alias) - HHV(series, period)"),
    'LLV': (2, 2, "Lowest Low Value (alias) - LLV(series, period)"),
    'BBTOP': (2, 2, "Bollinger Top Band - BBTOP(period, mult)"),
    'BBMID': (1, 2, "Bollinger Middle Band - BBMID(period) or BBMID(period, mult)"),
    'BBBOT': (2, 2, "Bollinger Bottom Band - BBBOT(period, mult)"),
    'BBPct': (2, 2, "Bollinger %B - BBPct(period, mult)"),
    'BBWidth': (2, 2, "Bollinger Width - BBWidth(period, mult)"),
    'VWMA': (1, 2, "Volume-Weighted MA - VWMA(period) or VWMA(series, period)"),
    'WMA': (1, 2, "Weighted MA - WMA(period) or WMA(series, period)"),
    'DEMA': (1, 2, "Double EMA - DEMA(period) or DEMA(series, period)"),
    'TEMA': (1, 2, "Triple EMA - TEMA(period) or TEMA(series, period)"),
    'MACD': (2, 2, "MACD - MACD(fast, slow)"),
    'MACDS': (3, 3, "MACD Signal - MACDS(fast, slow, signal)"),
    'MACDH': (3, 3, "MACD Histogram - MACDH(fast, slow, signal)"),
    'STOC': (2, 2, "Stochastic - STOC(period, smooth)"),
    'OBV': (1, 1, "On Balance Volume - OBV(period)"),
    'Sum': (2, 2, "Rolling Sum - Sum(series, period)"),
    'SumSQ': (2, 2, "Rolling sum of squares - SumSQ(series, period)"),
    'StdDev': (2, 2, "Standard Deviation - StdDev(series, period)"),
    'Variance': (2, 2, "Variance - Variance(series, period)"),
    'ESD': (2, 2, "Exponential Standard Deviation - ESD(series, period)"),
    'AESD': (2, 2, "Adaptive exponential standard deviation - AESD(series, factor)"),
    'ChaikinVol': (1, 1, "Chaikin Volatility - ChaikinVol(period)"),
    'BBTrend': (3, 3, "Bollinger band trend - BBTrend(len1, len2, mult)"),
    'BBTopF': (3, 3, "Bollinger band top over an arbitrary series - BBTopF(series, len, mult)"),
    'BBBotF': (3, 3, "Bollinger band bottom over an arbitrary series - BBBotF(series, len, mult)"),
    'BBPctF': (3, 3, "Bollinger %B over an arbitrary series - BBPctF(series, len, mult)"),
    'BBWidthF': (3, 3, "Bollinger width over an arbitrary series - BBWidthF(series, len, mult)"),
    'BBTrendF': (4, 4, "Bollinger trend over an arbitrary series - BBTrendF(series, len1, len2, mult)"),
    'StdErr': (2, 3, "Regression standard error - StdErr(series, period) or StdErr(series, x_series, period)"),
    'Slope': (2, 2, "Linear Regression Slope - Slope(series, period)"),
    'LinReg': (2, 2, "Linear Regression - LinReg(series, period)"),
    'Median': (2, 2, "Rolling Median - Median(series, period)"),
    'PercentRank': (2, 2, "Percent Rank - PercentRank(series, period)"),
    'CDF': (1, 1, "Normal CDF - CDF(value)"),
    'ICDF': (1, 1, "Normal inverse CDF - ICDF(value)"),
    'MinN': (3, 10, "Nth smallest of values - MinN(n, value1, value2, ...)"),
    'Kurtosis': (2, 2, "Rolling kurtosis - Kurtosis(series, period)"),
    'Skewness': (2, 2, "Rolling skewness - Skewness(series, period)"),
    'RankN': (3, 3, "Nth ranked value - RankN(rank, series, period)"),
    'RSquared': (2, 2, "R-squared - RSquared(series, period)"),
    'Correl': (3, 3, "Correlation - Correl(series1, series2, period)"),
    'CorrelAvg': (3, 5, "Average rolling correlation to the filtered symbol universe"),
    'CorrelMed': (3, 5, "Median rolling correlation to the filtered symbol universe"),
    'CorrelMin': (3, 5, "Minimum rolling correlation to the filtered symbol universe"),
    'CorrMinSym': (3, 5, "Symbol number with minimum rolling correlation in the filtered universe"),
    'CorrelMinSym': (3, 5, "Alias for CorrMinSym"),
    'CorrelMax': (3, 5, "Maximum rolling correlation to the filtered symbol universe"),
    'CorrelMaxSym': (3, 5, "Symbol number with maximum rolling correlation in the filtered universe"),
    'Spearman': (3, 3, "Rank correlation - Spearman(series1, series2, period)"),
    'Beta': (3, 3, "Regression beta - Beta(series, benchmark, period)"),
    'CountTrue': (2, 2, "Count True - CountTrue(condition, period)"),
    'TrueInRow': (2, 2, "Consecutive True - TrueInRow(condition, period)"),
    'SinceTrue': (2, 2, "Bars Since True - SinceTrue(series, period)"),
    'BarsSince': (1, 2, "RealTest alias for SinceTrue - BarsSince(expr[, period])"),
    # W18 script memory (Rust core only)
    'ValueWhen': (2, 3, "Value at the nth latest bar where cond was true - ValueWhen(cond, x[, n]) (Rust core)"),
    'AtEntry': (1, 1, "Value on the position's entry decision bar, in exit fields - AtEntry(x) (Rust core)"),
    'HighestSince': (2, 2, "Highest x since cond was last true - HighestSince(cond, x) (Rust core)"),
    'LowestSince': (2, 2, "Lowest x since cond was last true - LowestSince(cond, x) (Rust core)"),
    'Peak': (2, 3, "Nth most-recent confirmed zigzag peak value - Peak(series, pct[, n])"),
    'PeakBars': (2, 3, "Bars since Nth confirmed peak - PeakBars(series, pct[, n])"),
    'Trough': (2, 3, "Nth most-recent confirmed zigzag trough value - Trough(series, pct[, n])"),
    'TroughBars': (2, 3, "Bars since Nth confirmed trough - TroughBars(series, pct[, n])"),
    'Top': (3, 3, "Nth-largest value in a trailing window - Top(series, rank, period)"),
    'WhenTrue': (3, 3, "Value_series at the bar cond_series last fired - WhenTrue(cond, value, period)"),
    'SumSince': (3, 3, "Sum of value since condition last fired - SumSince(cond, value, period)"),
    'UntilTrue': (2, 2, "Forward-looking bars until cond fires; backtest-only, rejected in live - UntilTrue(cond, period)"),
    'SinceHigh': (1, 2, "Bars Since High - SinceHigh(period) or SinceHigh(series, period)"),
    'SinceLow': (1, 2, "Bars Since Low - SinceLow(period) or SinceLow(series, period)"),
    'HighestBars': (1, 2, "Bars since highest value - HighestBars(period) or HighestBars(series, period)"),
    'LowestBars': (1, 2, "Bars since lowest value - LowestBars(period) or LowestBars(series, period)"),
    'Cross': (2, 2, "Crossover - Cross(series1, series2)"),
    'Ref': (2, 2, "Reference past value - Ref(series, bars_back)"),
    'TR': (0, 0, "True Range - TR()"),
    'TrueRange': (0, 0, "True Range - TrueRange()"),
    'VolRank': (1, 2, "Volume percentile rank - VolRank(period) or VolRank(V, period)"),
    'PercentRankN': (3, 3, "PercentRankN - PercentRankN(percentile, series, period)"),
    'HMA': (1, 2, "Hull MA - HMA(period) or HMA(series, period)"),
    'KAMA': (1, 2, "Kaufman Adaptive MA - KAMA(period) or KAMA(series, period)"),
    'AEMA': (1, 2, "Adaptive EMA - AEMA(period) or AEMA(series, period)"),
    'ZLEMA': (1, 2, "Zero-Lag EMA - ZLEMA(period) or ZLEMA(series, period)"),
    'CRSI': (3, 3, "Connors RSI - CRSI(rsi_len, streak_len, rank_len)"),
    'SAR': (2, 2, "Parabolic SAR - SAR(acceleration, max_acceleration)"),
    'SuperTrend': (2, 2, "SuperTrend - SuperTrend(period, multiplier)"),
    'STOCHRSI': (3, 4, "Stochastic RSI - STOCHRSI(length, rsi_length, k[, d])"),
    'MFI': (1, 1, "Money Flow Index - MFI(period)"),
    'WILLR': (1, 1, "Williams %R - WILLR(period)"),
    'CMO': (1, 1, "Chande Momentum Oscillator - CMO(period)"),
    'TSI': (2, 3, "True Strength Index - TSI(slow, fast[, signal])"),
    'TRIX': (1, 2, "TRIX - TRIX(length[, signal])"),
    'PPO': (2, 3, "Percentage Price Oscillator - PPO(fast, slow[, signal])"),
    'UO': (3, 3, "Ultimate Oscillator - UO(fast, medium, slow)"),
    'NATR': (1, 1, "Normalized ATR - NATR(period)"),
    'HVOL': (1, 1, "Historical volatility - HVOL(period)"),
    'KCTOP': (2, 2, "Keltner upper band - KCTOP(period, multiplier)"),
    'KCBOT': (2, 2, "Keltner lower band - KCBOT(period, multiplier)"),
    'KCMID': (2, 2, "Keltner middle band - KCMID(period, multiplier)"),
    'DCTOP': (1, 1, "Donchian upper band - DCTOP(period)"),
    'DCBOT': (1, 1, "Donchian lower band - DCBOT(period)"),
    'DCMID': (1, 1, "Donchian middle band - DCMID(period)"),
    'ADL': (0, 0, "Accumulation/Distribution Line - ADL()"),
    'CMF': (1, 1, "Chaikin Money Flow - CMF(period)"),
    'PVT': (0, 0, "Price-Volume Trend - PVT()"),
    'EOM': (1, 1, "Ease of Movement - EOM(period)"),
    'VO': (2, 2, "Volume Oscillator - VO(fast, slow)"),
    'ChaikinOsc': (2, 2, "Chaikin Oscillator - ChaikinOsc(fast, slow)"),
    'KER': (1, 2, "Kaufman Efficiency Ratio - KER(period) or KER(C, period)"),
    'ATHC': (0, 0, "All-time high close - ATHC()"),
    'PositionSum': (1, 2, "Aggregate over matching open positions - PositionSum(expr[, filter])"),
    'SetupSum': (1, 2, "Aggregate over current setup candidates - SetupSum(expr[, filter])"),
    'TradeStatAvg': (1, 3, "Average trade statistic - TradeStatAvg(stat[, lookback[, symbol]])"),
    'TradeStatMin': (1, 3, "Minimum trade statistic - TradeStatMin(stat[, lookback[, symbol]])"),
    'TradeStatMax': (1, 3, "Maximum trade statistic - TradeStatMax(stat[, lookback[, symbol]])"),
    'TradeStatSum': (1, 3, "Sum trade statistic - TradeStatSum(stat[, lookback[, symbol]])"),
    'TradeStatStdDev': (1, 3, "Population standard deviation - TradeStatStdDev(stat[, lookback[, symbol]])"),
    'Abs': (1, 1, "Absolute value - Abs(value)"),
    'Min': (2, 2, "Minimum - Min(a, b)"),
    'Max': (2, 2, "Maximum - Max(a, b)"),
    'CLAMP': (3, 3, "Clamp value into [lo, hi] - clamp(x, lo, hi)"),
    'Log': (1, 1, "Natural logarithm - Log(value)"),
    'Pow': (2, 2, "Power - Pow(base, exponent)"),
    'Sqr': (1, 1, "Square helper - Sqr(value)"),
    'Sqrt': (1, 1, "Square root - Sqrt(value)"),
    'rt_round': (1, 3, "Normalized RealTest step rounding (imported expressions only)"),
    'Sign': (1, 1, "Sign (-1, 0, 1) - Sign(value)"),
    'Sin': (1, 1, "Sine - Sin(radians)"),
    'Cos': (1, 1, "Cosine - Cos(radians)"),
    'Tan': (1, 1, "Tangent - Tan(radians)"),
    'ASin': (1, 1, "Arcsine - ASin(value in [-1, 1])"),
    'ACos': (1, 1, "Arccosine - ACos(value in [-1, 1])"),
    'ATan': (1, 1, "Arctangent - ATan(value)"),
    'ArcSin': (1, 1, "Arcsine - ArcSin(value in [-1, 1])"),
    'ArcCos': (1, 1, "Arccosine - ArcCos(value in [-1, 1])"),
    'ArcTan': (1, 1, "Arctangent - ArcTan(value)"),
    'TanH': (1, 1, "Hyperbolic tangent - TanH(value)"),
    'Logit': (1, 1, "Log-odds transform - Logit(p) for p in (0, 1)"),
    'NZ': (1, 2, "Replace NaN with fallback - nz(x) or nz(x, replacement)"),
    'If': (3, 3, "Conditional - If(condition, true_value, false_value)"),
    'NthOfMonth': (1, 1, "1 on the nth trading day of the month - NthOfMonth(n)"),
    'Daily': (1, 1, "Higher-timeframe wrapper - Daily(expr)"),
    'Weekly': (1, 1, "Higher-timeframe wrapper - Weekly(expr)"),
    'Hourly': (1, 1, "Higher-timeframe wrapper - Hourly(expr)"),
    'TF': (2, 3, "Generic timeframe wrapper - TF(code, expr[, lag])"),
    'OpeningReturn': (1, 1, "Opening-session snapshot helper - OpeningReturn(minutes)"),
    'SameClockRVOL': (1, 1, "Same-clock opening RVOL helper - SameClockRVOL(minutes)"),
    'OpeningRangeATR': (1, 1, "Opening-range width versus ATR helper - OpeningRangeATR(minutes)"),
    'PremarketOpen': (0, 0, "Premarket opening price summary - PremarketOpen()"),
    'PremarketHigh': (0, 0, "Premarket high summary - PremarketHigh()"),
    'PremarketLow': (0, 0, "Premarket low summary - PremarketLow()"),
    'PremarketClose': (0, 0, "Premarket close summary - PremarketClose()"),
    'PremarketVolume': (0, 0, "Premarket volume summary - PremarketVolume()"),
    'PremarketDollarVol': (0, 0, "Premarket dollar-volume summary - PremarketDollarVol()"),
    'PremarketVWAP': (0, 0, "Premarket VWAP summary - PremarketVWAP()"),
    'PremarketGap': (0, 0, "Premarket gap versus prior regular-session close - PremarketGap()"),
    'PremarketDollarVolVsADV': (0, 0, "Premarket dollar volume versus ADV - PremarketDollarVolVsADV()"),
    'PremarketRangeATR': (0, 0, "Premarket range versus ATR - PremarketRangeATR()"),
    'PremarketVWAPDistance': (0, 0, "Premarket close versus premarket VWAP - PremarketVWAPDistance()"),
    'PremarketCloseLocation': (0, 0, "Premarket close location in the premarket range - PremarketCloseLocation()"),
    # Cross-strategy functions
    'Extern': (1, 2, "Dependency marker / timeframe or cross-symbol reference / entry_setup gating"),
    # Calendar / date functions (0-arg, used as identifiers)
    'DayOfWeek': (0, 0, "Day of week (1=Mon, 7=Sun)"),
    'Month': (0, 0, "Current month (1-12)"),
    'Year': (0, 0, "Current year"),
    'BarNum': (0, 0, "Current bar number"),
    'BarDate': (0, 0, "Current bar date (YYYYMMDD format)"),
}


def _resolve_function_name(token: str) -> str | None:
    token_lower = token.lower()
    for func_name in VALID_FUNCTIONS:
        if func_name.lower() == token_lower:
            return func_name
    return None

# Cross-symbol aggregate functions (special syntax: #rank(expr), #avg(expr), #sum(expr), #count(expr))
AGGREGATE_FUNCTIONS = {
    "rank": (1, 1, "Cross-symbol rank (min-rank, NaNs ignored) - #rank(expr)"),
    "denserank": (1, 1, "Cross-symbol dense rank (no gaps; 1 = lowest, max = highest) - #denserank(expr)"),
    "sum": (1, 1, "Cross-symbol sum - #sum(expr)"),
    "avg": (1, 1, "Cross-symbol average - #avg(expr)"),
    "count": (1, 1, "Cross-symbol count of symbols with a value (not NaN), as RealTest - #count(expr)"),
    "median": (1, 1, "Cross-symbol median - #median(expr)"),
    "std": (1, 1, "Cross-symbol standard deviation - #std(expr)"),
    "highest": (1, 1, "Cross-symbol maximum value - #highest(expr)"),
    "lowest": (1, 1, "Cross-symbol minimum value - #lowest(expr)"),
    "pctrank": (1, 1, "Cross-symbol percentile rank - #pctrank(expr)"),
    "rtdenserank": (1, 1, "Normalized RealTest dense rank (imported expressions only)"),
    "rtpctrank": (1, 1, "Normalized RealTest percent rank (imported expressions only)"),
    "zscore": (1, 1, "Cross-symbol z-score - #zscore(expr)"),
    "percentile": (2, 3, "Cross-symbol percentile - #percentile(expr, p) or #percentile(expr, filter, p)"),
    "oneperdate": (1, 2, "Evaluate once per date and broadcast to all symbols - #oneperdate(expr)"),
    "onepersym": (1, 2, "Evaluate once per symbol and broadcast to all bars - #onepersym(expr)"),
    "bysect": (1, 1, "Apply a primary cross-sectional function separately per sector - #bysect(#rank(expr))"),
    "byindu": (1, 1, "Apply a primary cross-sectional function separately per industry - #byindu(#rank(expr))"),
}

TA_NAMESPACE_COMPLETIONS = {
    "ta.rsi": {
        "detail": "External-backed RSI via pandas-ta-classic; prefer first-class RSI() when you want Photon Wilder semantics.",
        "insert": "ta.rsi(${1:length})",
    },
    "ta.kc": {
        "detail": "Keltner Channel via pandas-ta-classic; use .upper, .middle, or .lower fields.",
        "insert": "ta.kc(${1:length}, ${2:1.5}).${3:upper}",
    },
    "ta.macd": {
        "detail": "MACD via pandas-ta-classic; use .value, .signal, or .hist fields.",
        "insert": "ta.macd(${1:12}, ${2:26}, ${3:9}).${4:value}",
    },
    "ta.squeeze": {
        "detail": "Squeeze Momentum via pandas-ta-classic; use .value, .on, .off, or .no fields.",
        "insert": "ta.squeeze(${1:20}, ${2:2}, ${3:1.5}).${4:value}",
    },
    "ta.supertrend": {
        "detail": "SuperTrend via pandas-ta-classic; use .value or direction fields.",
        "insert": "ta.supertrend(${1:7}, ${2:3}).${3:value}",
    },
    "ta.cmf": {
        "detail": "Chaikin Money Flow via pandas-ta-classic; returns NaN on symbols with no valid volume history.",
        "insert": "ta.cmf(${1:20})",
    },
    "ta.cdl_pattern": {
        "detail": "Candle-pattern helper; the currently validated native public-path pattern is inside, and broader patterns require TA-Lib.",
        "insert": "ta.cdl_pattern(${1:\"inside\"})",
    },
}

# Calendar and position identifiers (not function calls, just bare names)
CALENDAR_IDENTIFIERS = {
    'PeriodSelected': "1 when the bar is inside the active analysis window defined by engine date options, else 0",
    'EndOfDay': "1 on the scheduled final bar of the current session, else 0 (always 1 on daily bars)",
    'EndOfMonth': "1 on last trading day of month, else 0",
    'TradingDayOfMonth': "Trading day number within the month (1 on the month's first session)",
    'TradingDaysLeftInMonth': "Scheduled trading days left in the month after this session (0 on the last)",
    'EndOfQuarter': "1 on last trading day of quarter, else 0",
    'EndOfWeek': "1 on last trading day of ISO week, else 0",
    'EndOfYear': "1 on last trading day of year, else 0",
    'BarTime': "Bar clock time as HHMM (e.g. 930, 1545)",
    'DateBars': "Scheduled total bars in the current session under the active timeframe/session contract",
    'BarsLeft': "Scheduled bars remaining in the current session after this bar",
    'SessionOpen': "Session open price for current bar's session",
    'SessionHigh': "Running session high up to current bar",
    'SessionLow': "Running session low up to current bar",
    'SessionVWAP': "Session VWAP up to current bar: sum((H+L+C)/3 x V) / sum(V) since the session start",
    'SessionBarNum': "1-based bar number within current session",
    'Day': "Day of month (1-31)",
    'DateMonth': "Month (1-12)",
    'DateYear': "Year (e.g., 2024)",
    'DayOfWeek': "Day of week (1=Mon, 7=Sun)",
    'BarNum': "Current bar number",
    'BarDate': "Current bar date (YYYYMMDD)",
}

# Position-related identifiers (available in exit expressions)
POSITION_IDENTIFIERS = {
    'bars_held': "Bars since entry (in exit expressions)",
    'fill_price': "Entry fill price (in exit expressions)",
    'position_shares': "Absolute active position size in shares/contracts",
    'is_exit': "1 in exit-side fill evaluation, 0 in entry-side fill evaluation",
    'high_since_entry': "Running high since entry; intrabar stops and limits see it through the prior close",
    'low_since_entry': "Running low since entry; intrabar stops and limits see it through the prior close",
    'close_high_since_entry': "Highest close since entry",
    'close_low_since_entry': "Lowest close since entry",
    'highest_since_entry': "Alias for high_since_entry",
    'lowest_since_entry': "Alias for low_since_entry",
    'trailing_high': "Alias for high_since_entry",
    'trailing_low': "Alias for low_since_entry",
    'trail_high': "Alias for high_since_entry",
    'trail_low': "Alias for low_since_entry",
}

_POSITION_IDENTIFIERS_LOWER = {key.lower() for key in POSITION_IDENTIFIERS}
RUNTIME_IDENTIFIERS = get_runtime_identifier_reference()

# Common identifiers that users/LLMs invent or port from other platforms.
# We intentionally do NOT accept these as valid identifiers; we emit an actionable warning instead.
COMMON_UNSUPPORTED_IDENTIFIERS = {
    "entry_price": "Not supported in expressions. Use fill_price (exit/order expressions) or model entry logic via entry_stop/entry_limit.",
    "unrealized_pct": "Not supported in advanced_fast expressions. Use fill_price plus current price (C) to compute: (C / fill_price - 1).",
    "unrealized_pnl": "Not supported in advanced_fast expressions. Use fill_price plus current price (C) to compute PnL proxy.",
    "volume_ma_20": "Use ma_volume_20 or MA(V,20).",
    "avg_volume_20": "Use ma_volume_20 or MA(V,20).",
    "positions": "Not supported as an expression identifier. Use PosCount for active-position counts in allocator fields.",
    "pending_orders": "Not supported as an expression identifier. Use PendingCount for pending-entry counts in allocator fields.",
}

# Valid operators
VALID_OPERATORS = {'>', '<', '>=', '<=', '==', '!=', '&', '|', 'and', 'or', 'not', '+', '-', '*', '**', '/', '//', '%', '(', ')'}


class ExpressionValidator:
    """Validates PhotonTest expressions for syntax and semantic errors."""

    _LIVE_DEPENDENCY_EXTERN_FIELDS = {
        "entry_setup",
        "setup_skip",
        "setup_score",
        "quantity_expr",
        "exit_rule",
        "entry_limit",
        "entry_stop",
        "exit_limit",
        "exit_stop",
        "limit_extra",
    }

    _LIVE_SYMBOL_EXTERN_FIELDS = {
        "entry_setup",
        "setup_skip",
        "setup_score",
        "quantity_expr",
        "exit_rule",
        "entry_limit",
        "entry_stop",
        "exit_stop",
        "exit_limit",
    }

    _LIVE_STRATEGY_GATE_EXTERN_FIELDS = {
        "entry_setup",
        "setup_skip",
        "quantity_expr",
        "exit_rule",
        "entry_limit",
        "entry_stop",
        "exit_limit",
        "exit_stop",
    }
    
    def __init__(
        self,
        available_columns: Optional[Set[str]] = None,
        field_name: Optional[str] = None,
        live_safe: bool = False,
        source_timeframe: str | None = None,
        strat_data_names: Optional[Set[str]] = None,
    ):
        """Initialize validator with optional custom columns.
        
        Args:
            available_columns: Additional column names available in data
        """
        self.available_columns = VALID_COLUMNS.copy()
        if available_columns:
            self.available_columns.update(available_columns)
        self.field_name = normalize_field_name(field_name)
        self.live_safe = live_safe
        self.source_timeframe = source_timeframe
        self.strat_data_names = set(strat_data_names or ())
    
    def validate(self, expression: str) -> ValidationResult:
        """Validate an expression and return results.
        
        Args:
            expression: The expression string to validate
            
        Returns:
            ValidationResult with errors, warnings, and detected elements
        """
        if not expression or not expression.strip():
            return ValidationResult(valid=True)
        
        result = ValidationResult(valid=True)
        
        # Check for balanced parentheses
        self._check_parentheses(expression, result)
        
        # Check for balanced brackets
        self._check_brackets(expression, result)

        # Check for valid tokens
        self._check_tokens(expression, result)
        
        # Check for common mistakes
        self._check_common_mistakes(expression, result)

        try:
            form_issues = special_form_issues(
                expression, self.field_name, source_timeframe=self.source_timeframe,
                prepared_externs=True, strat_data_names=self.strat_data_names,
            )
        except ExpressionSyntaxError:
            form_issues = []
        for issue in form_issues:
            if issue.form == "Extern":
                if self.live_safe or self.field_name is None:
                    continue
            elif issue.code not in {
                "stateful_helper_wrong_field",
                "stateful_helper_argument_shape",
            }:
                continue
            if any(error.message == issue.message for error in result.errors):
                continue
            result.errors.append(ValidationError(
                message=issue.message,
                severity=ErrorSeverity.ERROR,
                start=0,
                end=len(expression),
            ))

        if self.live_safe and any(
            info.kind == "library_symbol"
            and expression[info.first_arg_start:info.first_arg_end].strip().startswith("$")
            for info in self._find_extern_calls(expression)
        ):
            result.errors.append(ValidationError(
                message="Extern($SYMBOL, expression) is research-only; live cross-symbol semantics are unchanged",
                severity=ErrorSeverity.ERROR,
                start=0,
                end=len(expression),
            ))
        
        # Determine validity
        result.valid = len(result.errors) == 0
        
        return result

    def _find_extern_calls(self, expr: str) -> List[ExternCallInfo]:
        infos: List[ExternCallInfo] = []
        offset = 0
        while True:
            match = re.search(r'\bExtern\s*\(', expr[offset:], re.IGNORECASE)
            if match is None:
                break
            start = offset + match.start()
            open_paren = offset + match.end() - 1
            depth = 0
            end = open_paren
            found = False
            for idx in range(open_paren, len(expr)):
                char = expr[idx]
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0:
                        end = idx + 1
                        found = True
                        break
            if not found:
                break

            args_start = open_paren + 1
            args: List[Tuple[str, int, int]] = []
            depth = 0
            current_start = args_start
            for idx in range(args_start, end - 1):
                char = expr[idx]
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                elif char == ',' and depth == 0:
                    args.append((expr[current_start:idx], current_start, idx))
                    current_start = idx + 1
            if current_start <= end - 1:
                args.append((expr[current_start:end - 1], current_start, end - 1))

            first_arg_start = first_arg_end = args_start
            second_arg_start = second_arg_end = args_start
            if args:
                _, first_arg_start, first_arg_end = args[0]
            if len(args) >= 2:
                _, second_arg_start, second_arg_end = args[1]
            kind, error = "unsupported", None
            try:
                node = parse_special_form_expression(expr[start:end])
                if isinstance(node, FuncCall):
                    form = classify_extern(node, source_timeframe=self.source_timeframe)
                    kind, error = form.kind, form.error
            except ExpressionSyntaxError:
                pass

            infos.append(ExternCallInfo(
                start=start,
                end=end,
                first_arg_start=first_arg_start,
                first_arg_end=first_arg_end,
                second_arg_start=second_arg_start,
                second_arg_end=second_arg_end,
                arg_count=len(args),
                kind=kind,
                error=error,
            ))
            offset = open_paren + 1
        return infos

    @staticmethod
    def _position_in_ranges(position: int, ranges: List[Tuple[int, int]]) -> bool:
        return any(start <= position < end for start, end in ranges)

    @staticmethod
    def _quoted_string_ranges(expr: str) -> List[Tuple[int, int]]:
        ranges: List[Tuple[int, int]] = []
        quote: str | None = None
        start = -1
        escaped = False
        for idx, char in enumerate(expr):
            if quote is None:
                if char in {'"', "'"}:
                    quote = char
                    start = idx
                continue
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == quote:
                ranges.append((start, idx + 1))
                quote = None
                start = -1
        return ranges

    @staticmethod
    def _find_matching_paren(expr: str, open_paren: int) -> int | None:
        depth = 0
        quote: str | None = None
        escaped = False
        for idx in range(open_paren, len(expr)):
            char = expr[idx]
            if quote is not None:
                if escaped:
                    escaped = False
                    continue
                if char == "\\":
                    escaped = True
                    continue
                if char == quote:
                    quote = None
                continue
            if char in {'"', "'"}:
                quote = char
                continue
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
                if depth == 0:
                    return idx
        return None

    @staticmethod
    def _split_top_level_args_with_offsets(text: str) -> List[Tuple[str, int, int]]:
        parts: List[Tuple[str, int, int]] = []
        depth = 0
        quote: str | None = None
        escaped = False
        current_start = 0
        for idx, char in enumerate(text):
            if quote is not None:
                if escaped:
                    escaped = False
                    continue
                if char == "\\":
                    escaped = True
                    continue
                if char == quote:
                    quote = None
                continue
            if char in {'"', "'"}:
                quote = char
                continue
            if char == '(':
                depth += 1
                continue
            if char == ')':
                depth -= 1
                continue
            if char == ',' and depth == 0:
                parts.append((text[current_start:idx], current_start, idx))
                current_start = idx + 1
        if current_start <= len(text):
            parts.append((text[current_start:], current_start, len(text)))
        return [part for part in parts if part[0].strip()]

    @staticmethod
    def _find_top_level_equals_index(text: str) -> int | None:
        depth = 0
        quote: str | None = None
        escaped = False
        for idx, char in enumerate(text):
            if quote is not None:
                if escaped:
                    escaped = False
                    continue
                if char == "\\":
                    escaped = True
                    continue
                if char == quote:
                    quote = None
                continue
            if char in {'"', "'"}:
                quote = char
                continue
            if char == '(':
                depth += 1
                continue
            if char == ')':
                depth -= 1
                continue
            if char == '=' and depth == 0:
                return idx
        return None

    def _find_ta_keyword_parts(self, expr: str) -> List[Tuple[int, int, int]]:
        parts: List[Tuple[int, int, int]] = []
        offset = 0
        ta_call_pattern = re.compile(r'\bta\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?\s*\(', re.IGNORECASE)
        while True:
            match = ta_call_pattern.search(expr, offset)
            if match is None:
                break
            open_paren = match.end() - 1
            close_paren = self._find_matching_paren(expr, open_paren)
            if close_paren is None:
                break
            args_text = expr[open_paren + 1 : close_paren]
            for arg_text, arg_start, _arg_end in self._split_top_level_args_with_offsets(args_text):
                eq_idx = self._find_top_level_equals_index(arg_text)
                if eq_idx is None:
                    continue
                keyword = arg_text[:eq_idx].strip()
                if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', keyword):
                    continue
                keyword_rel_start = arg_text.find(keyword)
                absolute_keyword_start = open_paren + 1 + arg_start + keyword_rel_start
                absolute_keyword_end = absolute_keyword_start + len(keyword)
                absolute_eq = open_paren + 1 + arg_start + eq_idx
                parts.append((absolute_keyword_start, absolute_keyword_end, absolute_eq))
            offset = close_paren + 1
        return parts
    
    def _check_parentheses(self, expr: str, result: ValidationResult):
        """Check for balanced parentheses."""
        depth = 0
        positions = []
        for i, char in enumerate(expr):
            if char == '(':
                depth += 1
                positions.append(i)
            elif char == ')':
                depth -= 1
                if depth < 0:
                    result.errors.append(ValidationError(
                        message="Unmatched closing parenthesis",
                        severity=ErrorSeverity.ERROR,
                        start=i, end=i+1
                    ))
                    depth = 0  # Reset
                elif positions:
                    positions.pop()
        
        if depth > 0 and positions:
            for pos in positions:
                result.errors.append(ValidationError(
                    message="Unclosed parenthesis",
                    severity=ErrorSeverity.ERROR,
                    start=pos, end=pos+1
                ))
    
    def _check_brackets(self, expr: str, result: ValidationResult):
        """Check for balanced brackets and valid offset syntax."""
        # First check for balanced brackets
        depth = 0
        open_positions = []
        for i, char in enumerate(expr):
            if char == '[':
                depth += 1
                open_positions.append(i)
            elif char == ']':
                depth -= 1
                if depth < 0:
                    result.errors.append(ValidationError(
                        message="Unmatched closing bracket",
                        severity=ErrorSeverity.ERROR,
                        start=i, end=i+1
                    ))
                    depth = 0
                elif open_positions:
                    open_positions.pop()
        
        if depth > 0 and open_positions:
            for pos in open_positions:
                result.errors.append(ValidationError(
                    message="Unclosed bracket",
                    severity=ErrorSeverity.ERROR,
                    start=pos, end=pos+1
                ))
        
        # Find all bracket expressions and validate content
        bracket_pattern = re.compile(r'\[([^\]]*)\]')
        for m in bracket_pattern.finditer(expr):
            content = m.group(1)
            start, end = m.start(), m.end()
            
            # Check if content is a valid integer
            if not content.strip():
                result.errors.append(ValidationError(
                    message="Empty bracket - expected offset number like [1]",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=end
                ))
            elif not re.match(r'^\s*\d+\s*$', content) and not self._known_dynamic_offset(content):
                result.errors.append(ValidationError(
                    message=f"Invalid offset '{content}' - expected positive integer",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=end,
                    suggestion=f"[{abs(int(float(content)))}]" if content.lstrip('-').isdigit() else None
                ))

    def _known_dynamic_offset(self, content: str) -> bool:
        """Use the engine grammar for offsets containing known series/runtime names."""
        try:
            ast = parse_expression(content)
        except ExpressionSyntaxError:
            return False
        variables = [node.name for node in walk(ast) if isinstance(node, Variable)]
        # Literal offsets keep the nonnegative-integer rule above. Runtime
        # integer/range checks remain with the canonical expression evaluator.
        return bool(variables) and all(
            canonical_runtime_identifier(name) is not None
            or name in self.available_columns
            or name.upper() in self.available_columns
            or name.lower() in COLUMN_ALIASES
            for name in variables
        )
    
    def _check_tokens(self, expr: str, result: ValidationResult):
        """Check for valid tokens (columns, indicators, functions)."""
        # Extract potential identifiers, including audited dotted aliases like S.Equity.
        identifier_pattern = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\b')
        extern_infos = self._find_extern_calls(expr)
        ta_field_ranges = find_ta_field_ranges(expr)
        ta_keyword_ranges = [(start, end) for start, end, _eq in self._find_ta_keyword_parts(expr)]
        quoted_ranges = self._quoted_string_ranges(expr)
        skip_ranges: List[Tuple[int, int]] = []
        for info in extern_infos:
            if info.kind in {"dependency", "strategy_gate", "strategy_statistics", "strategy_state"}:
                skip_ranges.append((info.first_arg_start, info.end - 1))
            elif info.kind in {"library_symbol", "timeframe"}:
                skip_ranges.append((info.first_arg_start, info.first_arg_end))
        
        for m in identifier_pattern.finditer(expr):
            token = m.group(1)
            start, end = m.start(), m.end()
            if self._position_in_ranges(start, skip_ranges):
                continue
            if self._position_in_ranges(start, quoted_ranges):
                continue
            if any(start >= range_start and end <= range_end for range_start, range_end in ta_field_ranges):
                continue
            if any(start >= range_start and end <= range_end for range_start, range_end in ta_keyword_ranges):
                continue
            
            # Skip known operators
            if token.lower() in {'and', 'or', 'not', 'true', 'false', 'nan'}:
                continue
            
            # Check if it's a column
            if token in self.available_columns or token.upper() in self.available_columns:
                result.detected_columns.add(token.upper() if len(token) == 1 else token)
                continue
            
            # Check if it's an alias
            if token.lower() in COLUMN_ALIASES:
                result.detected_columns.add(COLUMN_ALIASES[token.lower()])
                continue
            
            # Check if it's a calendar identifier (EndOfMonth, Day, etc.)
            if token in CALENDAR_IDENTIFIERS:
                continue  # Valid, no warning needed
            
            canonical_runtime_name = canonical_runtime_identifier(token)
            if canonical_runtime_name is not None or token in POSITION_IDENTIFIERS or token.lower() in _POSITION_IDENTIFIERS_LOWER:
                if self.field_name is None:
                    continue
                allowed_runtime = tuple(get_allowed_runtime_identifiers(self.field_name))
                if canonical_runtime_name in allowed_runtime:
                    continue
                allowed_preview = ", ".join(allowed_runtime[:8]) or "no runtime identifiers"
                result.warnings.append(ValidationError(
                    message=f"Identifier '{token}' is not available in {self.field_name}",
                    severity=ErrorSeverity.WARNING,
                    start=start, end=end,
                    suggestion=f"Allowed runtime identifiers here: {allowed_preview}",
                ))
                continue
            
            # Check if it's a function call (followed by parenthesis)
            if end < len(expr) and expr[end:].lstrip().startswith('('):
                # Special case: aggregate functions use "#rank(...)" syntax, so we see token="rank"
                # preceded by '#'. Treat these as valid and validate arity against AGGREGATE_FUNCTIONS.
                is_agg = start > 0 and expr[start - 1] == '#' and token.lower() in AGGREGATE_FUNCTIONS
                if is_agg:
                    result.detected_functions.add(f"#{token.lower()}")
                    self._validate_function_call(expr, m, result)
                    continue
                func_name = _resolve_function_name(token)
                if func_name is not None:
                    result.detected_functions.add(token)
                    self._validate_function_call(expr, m, result)
                    if self.live_safe and func_name == "UntilTrue":
                        result.errors.append(ValidationError(
                            message="UntilTrue() is backtest-only and rejected in live deployment validation",
                            severity=ErrorSeverity.ERROR,
                            start=start,
                            end=end,
                            suggestion="Use a live-safe rule such as SinceTrue(), BarsSince(), or a documented recipe.",
                        ))
                elif token.lower().startswith("ta."):
                    result.detected_functions.add(token)
                    self._validate_function_call(expr, m, result)
                else:
                    # Unknown function
                    suggestion = self._find_similar(token, list(VALID_FUNCTIONS.keys()))
                    result.warnings.append(ValidationError(
                        message=f"Unknown function '{token}'",
                        severity=ErrorSeverity.WARNING,
                        start=start, end=end,
                        suggestion=f"Did you mean '{suggestion}'?" if suggestion else None
                    ))
                continue
            
            # Check if it's an indicator pattern (like ma_20, rsi_14)
            is_indicator = False
            for ind_name, pattern in VALID_INDICATORS.items():
                if re.fullmatch(pattern, token, re.IGNORECASE):
                    result.detected_indicators.add(token)
                    is_indicator = True
                    break
            
            if is_indicator:
                continue
            
            # Unknown identifier - could be user variable or error
            if not token.startswith('_') and len(token) > 1:
                tip = COMMON_UNSUPPORTED_IDENTIFIERS.get(token) or COMMON_UNSUPPORTED_IDENTIFIERS.get(token.lower())
                if tip:
                    result.warnings.append(ValidationError(
                        message=f"Unsupported identifier '{token}'",
                        severity=ErrorSeverity.WARNING,
                        start=start, end=end,
                        suggestion=tip,
                    ))
                    continue
                all_known = (list(self.available_columns) + list(VALID_FUNCTIONS.keys()) + 
                            list(CALENDAR_IDENTIFIERS.keys()) + list(POSITION_IDENTIFIERS.keys()) + list(RUNTIME_IDENTIFIERS.keys()))
                suggestion = self._find_similar(token, all_known)
                result.warnings.append(ValidationError(
                    message=f"Unknown identifier '{token}' - is this a custom column?",
                    severity=ErrorSeverity.INFO,
                    start=start, end=end,
                    suggestion=f"Did you mean '{suggestion}'?" if suggestion else None
                ))
    
    def _validate_function_call(self, expr: str, match: re.Match, result: ValidationResult):
        """Validate function call arguments."""
        token = match.group(1)
        start = match.start()

        if token.lower() == 'extern':
            info = next((item for item in self._find_extern_calls(expr) if item.start == start), None)
            if info is None:
                return
            if info.kind == "timeframe":
                if info.error:
                    result.errors.append(ValidationError(
                        message=info.error, severity=ErrorSeverity.ERROR,
                        start=info.start, end=info.end,
                    ))
                return
            if info.kind == "strategy_statistics":
                return
            if info.kind == "dependency":
                if self.field_name is not None and self.field_name not in self._LIVE_DEPENDENCY_EXTERN_FIELDS:
                    result.warnings.append(ValidationError(
                        message=f"Extern() dependency markers are not supported in {self.field_name}",
                        severity=ErrorSeverity.WARNING,
                        start=info.start,
                        end=info.end,
                        suggestion="Use Extern(strategy_name) only in promoted live-safe dependency fields.",
                    ))
                return
            if info.kind == "strategy_gate":
                if self.field_name is not None and self.field_name not in self._LIVE_STRATEGY_GATE_EXTERN_FIELDS:
                    result.warnings.append(ValidationError(
                        message=f"Extern(@strategy, Shares = 0) gating is not supported in {self.field_name}",
                        severity=ErrorSeverity.WARNING,
                        start=info.start,
                        end=info.end,
                        suggestion="Use the promoted live-safe gate fields or keep the gate in entry_setup.",
                    ))
                return
            if info.kind == "library_symbol":
                if self.field_name is not None and self.field_name not in self._LIVE_SYMBOL_EXTERN_FIELDS:
                    result.warnings.append(ValidationError(
                        message=f"Extern(SYMBOL, expr) is a library/preprocessing feature, not a {self.field_name} runtime feature",
                        severity=ErrorSeverity.WARNING,
                        start=info.start,
                        end=info.end,
                        suggestion="Precompute cross-symbol series in the library layer before using them in strategy fields.",
                    ))
                inner_expr = expr[info.second_arg_start:info.second_arg_end]
                identifier_pattern = re.compile(
                    r'\b([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\b'
                )
                quoted_ranges = self._quoted_string_ranges(inner_expr)
                for identifier in identifier_pattern.finditer(inner_expr):
                    if self._position_in_ranges(identifier.start(), quoted_ranges):
                        continue
                    runtime_name = identifier.group(1)
                    canonical_name = canonical_runtime_identifier(runtime_name)
                    is_position_name = (
                        runtime_name in POSITION_IDENTIFIERS
                        or runtime_name.lower() in _POSITION_IDENTIFIERS_LOWER
                    )
                    if canonical_name is None and not is_position_name:
                        continue
                    token_start = info.second_arg_start + identifier.start()
                    result.warnings.append(ValidationError(
                        message=(
                            f"Runtime identifier '{runtime_name}' is not available inside the "
                            "Extern(SYMBOL, expr) referenced-symbol market-data snapshot"
                        ),
                        severity=ErrorSeverity.WARNING,
                        start=token_start,
                        end=token_start + len(runtime_name),
                        suggestion=(
                            "Keep position/runtime state outside Extern(SYMBOL, expr), or precompute "
                            "an explicit cross-symbol market-data series."
                        ),
                    ))
                return
            diagnostics = result.warnings if info.kind == "strategy_state" else result.errors
            diagnostics.append(ValidationError(
                message=info.error or "Unsupported Extern() form",
                severity=ErrorSeverity.WARNING if info.kind == "strategy_state" else ErrorSeverity.ERROR,
                start=info.start,
                end=info.end,
                suggestion="Use Extern(strategy_name), Extern(@strategy, Shares = 0) in promoted live-safe gate fields, or library Extern(SYMBOL, expr).",
            ))
            return
        
        # Find the function call including parentheses
        rest = expr[match.end():]
        if not rest.lstrip().startswith('('):
            return
        
        # Extract arguments
        paren_start = match.end() + len(rest) - len(rest.lstrip())
        depth = 0
        args_end = paren_start
        for i, char in enumerate(expr[paren_start:], paren_start):
            if char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
                if depth == 0:
                    args_end = i + 1
                    break
        
        args_str = expr[paren_start+1:args_end-1]

        if token.lower().startswith('ta.'):
            try:
                split_top_level_args(args_str)
            except Exception as exc:
                result.errors.append(ValidationError(
                    message=f"Invalid ta.* argument list: {exc}",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end,
                ))
                return
            ta_name = token.lower().split('.', 2)[1] if '.' in token else token.lower()
            if not ta_indicator_exists(ta_name):
                result.errors.append(ValidationError(
                    message=f"Unknown ta indicator '{token}'",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end,
                    suggestion="Use a valid pandas-ta-classic indicator name under the ta.* namespace.",
                ))
                return
            raw_args = split_top_level_args(args_str) if args_str.strip() else []
            decoded_args = []
            for raw in raw_args:
                eq_idx = self._find_top_level_equals_index(raw)
                if eq_idx is not None and eq_idx > 0 and raw[:eq_idx].strip():
                    key = raw[:eq_idx].strip()
                    value = raw[eq_idx + 1 :].strip()
                    lowered = value.lower()
                    if lowered == 'true':
                        decoded_args.append((key, True))
                    elif lowered == 'false':
                        decoded_args.append((key, False))
                    else:
                        decoded_args.append((key, value.strip('"\'')))
                else:
                    decoded_args.append(raw.strip().strip('"\''))
            support_error = ta_call_support_error(ta_name, decoded_args)
            if support_error is not None:
                result.errors.append(ValidationError(
                    message=support_error,
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end,
                ))
                return
            argument_error = ta_call_argument_error(ta_name, decoded_args)
            if argument_error is not None:
                result.errors.append(ValidationError(
                    message=argument_error,
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end,
                ))
            return
        
        # Count arguments (simple comma split, ignoring nested parens)
        if not args_str.strip():
            arg_count = 0
        else:
            # Count commas not inside parentheses
            arg_count = 1
            depth = 0
            for char in args_str:
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                elif char == ',' and depth == 0:
                    arg_count += 1
        
        # Check against function signature
        # Aggregate functions: "#rank(...)" etc
        if start > 0 and expr[start - 1] == '#' and token.lower() in AGGREGATE_FUNCTIONS:
            min_args, max_args, _ = AGGREGATE_FUNCTIONS[token.lower()]
            func_name = f"#{token.lower()}"
        else:
            func_name = _resolve_function_name(token)
            if func_name not in VALID_FUNCTIONS:
                return
            min_args, max_args, _ = VALID_FUNCTIONS[func_name]
            if arg_count < min_args:
                result.errors.append(ValidationError(
                    message=f"{func_name}() requires at least {min_args} argument(s), got {arg_count}",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end
                ))
            elif arg_count > max_args:
                result.errors.append(ValidationError(
                    message=f"{func_name}() accepts at most {max_args} argument(s), got {arg_count}",
                    severity=ErrorSeverity.ERROR,
                    start=start, end=args_end
                ))
    
    def _check_common_mistakes(self, expr: str, result: ValidationResult):
        """Check for common mistakes and suggest fixes."""
        extern_eq_ranges = [
            (info.start, info.end)
            for info in self._find_extern_calls(expr)
            if info.kind == "strategy_gate"
        ]
        ta_keyword_eq_ranges = [(eq_pos, eq_pos + 1) for _start, _end, eq_pos in self._find_ta_keyword_parts(expr)]
        # Check for = instead of ==
        single_eq = re.compile(r'(?<![<>=!])=(?!=)')
        for m in single_eq.finditer(expr):
            if self._position_in_ranges(m.start(), extern_eq_ranges):
                continue
            if self._position_in_ranges(m.start(), ta_keyword_eq_ranges):
                continue
            result.errors.append(ValidationError(
                message="Use '==' for comparison, not '='",
                severity=ErrorSeverity.ERROR,
                start=m.start(), end=m.end(),
                suggestion="=="
            ))
        
        # Check for && instead of &
        if '&&' in expr:
            idx = expr.index('&&')
            result.warnings.append(ValidationError(
                message="Use '&' or 'and' for logical AND, not '&&'",
                severity=ErrorSeverity.WARNING,
                start=idx, end=idx+2,
                suggestion="&"
            ))
        
        # Check for || instead of |
        if '||' in expr:
            idx = expr.index('||')
            result.warnings.append(ValidationError(
                message="Use '|' or 'or' for logical OR, not '||'",
                severity=ErrorSeverity.WARNING,
                start=idx, end=idx+2,
                suggestion="|"
            ))
        
        # Check for missing operator between terms
        missing_op = re.compile(r'\)\s*[a-zA-Z]|\d\s+[a-zA-Z](?!nd\b|r\b)')
        for m in missing_op.finditer(expr):
            result.warnings.append(ValidationError(
                message="Possible missing operator",
                severity=ErrorSeverity.WARNING,
                start=m.start(), end=m.end()
            ))
    
    def _find_similar(self, token: str, candidates: List[str], threshold: float = 0.6) -> Optional[str]:
        """Find most similar string from candidates using simple matching."""
        token_lower = token.lower()
        best_match = None
        best_score = 0
        
        for candidate in candidates:
            candidate_lower = candidate.lower()
            # Simple prefix match
            if candidate_lower.startswith(token_lower) or token_lower.startswith(candidate_lower):
                score = len(set(token_lower) & set(candidate_lower)) / max(len(token_lower), len(candidate_lower))
                if score > best_score and score >= threshold:
                    best_score = score
                    best_match = candidate
        
        return best_match


def validate_expression(
    expression: str,
    available_columns: Optional[Set[str]] = None,
    field_name: Optional[str] = None,
    live_safe: bool = False,
    source_timeframe: str | None = None,
    strat_data_names: Optional[Set[str]] = None,
) -> ValidationResult:
    """Convenience function to validate an expression.
    
    Args:
        expression: The expression to validate
        available_columns: Optional set of additional valid column names
        
    Returns:
        ValidationResult with validation details
    """
    validator = ExpressionValidator(available_columns, field_name=field_name, live_safe=live_safe,
                                    source_timeframe=source_timeframe, strat_data_names=strat_data_names)
    return validator.validate(expression)


def get_expression_completions(prefix: str, context: str = "", available_columns: Optional[Set[str]] = None) -> List[dict]:
    """Get autocomplete suggestions for expression editor.
    
    Args:
        prefix: Current word being typed
        context: Full expression context
        available_columns: Optional set of additional data-field identifiers available for this datasource
        
    Returns:
        List of completion items with label, detail, insertText
    """
    completions = []
    prefix_lower = prefix.lower()
    
    # Add column suggestions
    for col in ['O', 'H', 'L', 'C', 'V']:
        col_names = {'O': 'Open', 'H': 'High', 'L': 'Low', 'C': 'Close', 'V': 'Volume'}
        if col.lower().startswith(prefix_lower) or col_names[col].lower().startswith(prefix_lower):
            completions.append({
                'label': col,
                'detail': col_names[col],
                'insertText': col,
                'kind': 'variable',
            })

    # Add extra data fields (if provided)
    if available_columns:
        for col in sorted(set(available_columns)):
            if not isinstance(col, str) or not col:
                continue
            if col in {'O', 'H', 'L', 'C', 'V', 'Open', 'High', 'Low', 'Close', 'Volume'}:
                continue
            if col.lower().startswith(prefix_lower):
                completions.append({
                    'label': col,
                    'detail': 'Data field',
                    'insertText': col,
                    'kind': 'variable',
                })
    
    # Add function suggestions
    for func, (min_args, max_args, desc) in VALID_FUNCTIONS.items():
        if func.lower().startswith(prefix_lower):
            # Build snippet with placeholders
            if max_args == 0:
                snippet = f"{func}()"
            elif max_args == 1:
                snippet = f"{func}(${{1:value}})"
            elif max_args == 2:
                snippet = f"{func}(${{1:series}}, ${{2:period}})"
            else:
                args = ', '.join(f"${{{i+1}:arg{i+1}}}" for i in range(max_args))
                snippet = f"{func}({args})"
            
            completions.append({
                'label': func,
                'detail': desc,
                'insertText': snippet,
                'insertTextRules': 4,  # InsertAsSnippet
                'kind': 'function',
            })

    for agg_name, (_, _, desc) in AGGREGATE_FUNCTIONS.items():
        label = f"#{agg_name}"
        agg_prefix_ok = label.startswith(prefix_lower) or (not prefix_lower.startswith('#') and agg_name.startswith(prefix_lower))
        if not agg_prefix_ok:
            continue
        if agg_name in {"bysect", "byindu"}:
            snippet = f"#{agg_name}(${{1:#rank(${{2:expr}})}})"
        elif agg_name == "percentile":
            snippet = "#percentile(${1:expr}, ${2:50})"
        else:
            snippet = f"#{agg_name}(${{1:expr}})"
        completions.append({
            'label': label,
            'detail': desc,
            'insertText': snippet,
            'insertTextRules': 4,
            'kind': 'function',
        })

    if 'extern'.startswith(prefix_lower):
        completions.append({
            'label': 'Extern',
            'detail': 'Dependency marker / cross-symbol reference / entry_setup gating',
            'insertText': 'Extern(${1:strategy_or_symbol})',
            'insertTextRules': 4,
            'kind': 'function',
        })

    for label, meta in TA_NAMESPACE_COMPLETIONS.items():
        if label.startswith(prefix_lower) or (prefix_lower in {'ta', 'ta.'} and label.startswith('ta.')):
            completions.append({
                'label': label,
                'detail': meta['detail'],
                'insertText': meta['insert'],
                'insertTextRules': 4,
                'kind': 'function',
            })
    
    # Add indicator suggestions (common patterns)
    indicators = [
        ('ma_', 'Moving Average - ma_20, ma_50'),
        ('ema_', 'Exponential MA - ema_12, ema_26'),
        ('rsi_', 'RSI - rsi_14'),
        ('atr_', 'ATR - atr_14'),
        ('roc_', 'Rate of Change - roc_10'),
        ('adx_', 'ADX - adx_14'),
        ('highest_', 'Highest - highest_20'),
        ('lowest_', 'Lowest - lowest_20'),
    ]
    for ind, desc in indicators:
        if ind.startswith(prefix_lower):
            completions.append({
                'label': ind,
                'detail': desc,
                'insertText': ind + "${1:period}",
                'insertTextRules': 4,
                'kind': 'property',
            })
    
    # Add calendar identifier suggestions
    for ident, desc in CALENDAR_IDENTIFIERS.items():
        if ident.lower().startswith(prefix_lower):
            completions.append({
                'label': ident,
                'detail': desc,
                'insertText': ident,
                'kind': 'constant',
            })
    
    # Add position identifier suggestions
    for ident, desc in POSITION_IDENTIFIERS.items():
        if ident.lower().startswith(prefix_lower):
            completions.append({
                'label': ident,
                'detail': desc,
                'insertText': ident,
                'kind': 'constant',
            })

    for ident, desc in RUNTIME_IDENTIFIERS.items():
        if ident.lower().startswith(prefix_lower) and ident not in POSITION_IDENTIFIERS:
            completions.append({
                'label': ident,
                'detail': desc,
                'insertText': ident,
                'kind': 'constant',
            })
    
    return completions


# Export available functions and indicators for UI
def get_all_functions() -> dict:
    """Get all available functions with their signatures."""
    return VALID_FUNCTIONS.copy()

def get_all_indicators() -> List[str]:
    """Get all available indicator base names."""
    return list(VALID_INDICATORS.keys())

def get_calendar_identifiers() -> dict:
    """Get all calendar/date identifiers with descriptions."""
    return CALENDAR_IDENTIFIERS.copy()

def get_position_identifiers() -> dict:
    """Get all position-related identifiers with descriptions."""
    return POSITION_IDENTIFIERS.copy()


def get_runtime_identifiers(field_name: Optional[str] = None) -> dict:
    """Get runtime-only identifiers with optional field filtering."""
    return get_runtime_identifier_reference(field_name)


def _signature(name: str, min_args: int, max_args: int, desc: str) -> str:
    """'MA(period) or MA(series, period)' from the description, else the argument count."""
    tail = str(desc).split(" - ", 1)[-1]
    if tail != desc and "(" in tail:
        return tail
    return f"{name}({min_args}..{max_args} args): {desc}" if max_args else f"{name}: {desc}"


def _compact_expression_reference() -> dict:
    """Function names and signatures only (a few KB); mode='full' has the contracts."""
    functions = sorted(
        _signature(name, int(lo), int(hi), desc)
        for name, (lo, hi, desc) in get_all_functions().items()
        # Engine-internal spellings: scripts write EMA/ASIN/ACOS/ATAN.
        if not (name.startswith("RT_") or name == "RTEMA")
    )
    return {
        "mode": "compact",
        "applies_to": "PTS/DSL formulas. For .rts scripts read the language_guide tool, section 'Formulas'.",
        "columns": sorted(VALID_COLUMNS),
        "functions": functions,
        "aggregate_functions": sorted(
            _signature(f"#{name}", int(lo), int(hi), desc) for name, (lo, hi, desc) in AGGREGATE_FUNCTIONS.items()
        ),
        "notes": [
            "Prefer function forms such as MA(20), RSI(14), ATR(7), HHV(H,252) over invented variable names.",
            "Cross-symbol aggregates (#rank, #avg, ...) work across the symbol universe on each date.",
            "mode='full' adds descriptions, field contracts, the ta.* namespace and indicator patterns.",
        ],
    }


def get_expression_reference(include_patterns: bool = True, mode: str = "full") -> dict:
    """Return a structured, programmatic reference for expression building.

    This is meant for both UI and agent tools: it reflects the validator's
    supported identifiers and function signatures.
    """
    mode_norm = str(mode or "full").strip().lower()
    if mode_norm == "compact":
        return _compact_expression_reference()
    functions = {
        name: {"min_args": int(min_args), "max_args": int(max_args), "description": str(desc)}
        for name, (min_args, max_args, desc) in get_all_functions().items()
    }
    indicators = {name: {"base": name} for name in get_all_indicators()}
    if include_patterns:
        for base, meta in indicators.items():
            meta["pattern"] = VALID_INDICATORS.get(base, "")

    notes = [
        "Prefer function forms like MA(20), RSI(14), ATR(7), HHV(H,252), MA(V,30) instead of inventing indicator variable names.",
        "Position identifiers like bars_held/fill_price are only valid in exit/order expressions (engine_advanced_fast).",
        "Bollinger: for k=2, legacy names bbtop_20/bbmid_20/bbbot_20 are supported; bbtop_20_2 variants may also appear.",
        "Derived helpers: volume_ratio is available when MA(V,20) / ma_volume_20 is computed (volume_ratio = V / ma_volume_20).",
        "Cross-symbol aggregates: #rank(expr), #denserank(expr), #avg(expr), #sum(expr), #count(expr), #highest(expr), #lowest(expr), #oneperdate(expr), #onepersym(expr), #bysect(#rank(expr)), #byindu(#rank(expr)). These operate across the symbol universe for each date.",
        "The ta.* namespace is supported as an external-backed indicator surface. Multi-output calls use a field accessor, for example ta.kc(20, 1.5).upper or ta.squeeze(20, 2, 1.5).on.",
        "First-class indicators remain the canonical Photon contract. ta.rsi(14) is not guaranteed to be numerically identical to RSI(14); use the first-class form when you want Photon-specific semantics.",
        "ta.* volume-dependent indicators return all-NaN on symbols with no valid non-zero volume history instead of silently substituting zeros.",
        "Timeframe-wrapped inferred-input forms such as ta.rsi(Daily(C), 14) normalize to the same canonical request as Daily(ta.rsi(14)).",
        "Extern(SYMBOL, ta.*) is legal in library/preprocessing expressions. Extern() remains restricted in strategy runtime fields exactly as documented by the field matrix.",
        "ta.cdl_pattern(...) currently exposes the validated native inside pattern directly on the public path; broader candle patterns require TA-Lib in the active environment.",
    ]
    base = {
        "columns": sorted(list(VALID_COLUMNS)),
        "functions": functions,
        "aggregate_functions": {
            f"#{k}": {"min_args": int(v[0]), "max_args": int(v[1]), "description": str(v[2])}
            for k, v in AGGREGATE_FUNCTIONS.items()
        },
        "indicator_bases": sorted(list(get_all_indicators())),
        "calendar_identifiers": get_calendar_identifiers(),
        "position_identifiers": get_position_identifiers(),
        "runtime_identifiers": get_runtime_identifiers(),
        "field_contracts": get_field_contract_reference(),
        "special_form_contract": get_special_form_reference(),
        "ta_namespace": {
            "support_status": "First-class public support",
            "implementation_backing": "external-backed",
            "common_completions": TA_NAMESPACE_COMPLETIONS,
            "policies": {
                "equivalence": "No exact numerical identity is promised between first-class indicators and ta.* unless the spec says so explicitly.",
                "live_behavior": "The live path recomputes the full ta series and reads the last value; no custom streaming state is maintained.",
                "timeframe_normalization": "Daily(ta.x(...)) and ta.x(Daily(base_input), ...) normalize to one canonical request when the wrapped input is an inferred OHLCV input.",
                "extern_legality": "Extern(SYMBOL, ta.*) is legal in library expressions; strategy-field Extern legality stays bounded by the field contract.",
                "candle_patterns": "ta.cdl_pattern() currently treats the inside pattern as the validated native public-path case; broader patterns fail validation when TA-Lib is unavailable.",
            },
        },
        "notes": notes,
    }
    if mode_norm != "compact":
        base["column_aliases"] = dict(COLUMN_ALIASES)
        base["indicators"] = indicators
    return base
