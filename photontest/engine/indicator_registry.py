"""Central indicator naming and post-process registry.

High-level properties:
- This module owns the mapping between DSL function calls, flat indicator matrix
  names, compute-indicator request payloads, and single-series post-process
  dispatch.
- Request parsing lives here so the request contract used by
  ``engine.indicators.compute_indicators()`` has one source of truth.
- Some entries such as ATR/ADX/CCI intentionally parse as post-process
  signatures even though they cannot run on a single series. That lets callers
  raise a precise recovery-oriented error instead of silently falling through to
  a generic unknown-function path.
- Post-process membership is derived from the registry so naming additions do
    not drift across multiple hand-maintained lists.
"""

from __future__ import annotations

import inspect
from functools import partial
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

from photontest.expr_ast import BinOp, Expr, FuncCall, Number, Variable
from photontest.expr_constants import OHLCV_BASES
from photontest.own_bars import OwnRows, on_own_rows
from photontest.realtest_indicators import REALTEST_SERIES_FUNCTIONS, REALTEST_WINDOW_FUNCTIONS, realtest_ema_2d, realtest_series_2d
from photontest.indicators_v2 import (
    _athc_2d,
    _aesd_2d,
    _bbbotf_2d,
    _bbpctf_2d,
    _bbtopf_2d,
    _bbtrendf_2d,
    _bbwidthf_2d,
    _ema_2d,
    _esd_2d,
    _ker_2d,
    _kurtosis_2d,
    _percentrank_2d,
    _roc_2d,
    _rma_2d,
    _rrsi_2d,
    _roll_max_2d,
    _roll_min_2d,
    _roll_sum_2d,
    _rsquared_2d,
    _rsi_wilder_2d,
    _stderr_2d,
    _skewness_2d,
    _sma_2d,
    _stddev_2d,
    _sumsq_2d,
    _variance_2d,
)
from photontest.ta_namespace import ta_ast_to_matrix_name, ta_spec_from_matrix_name


NamingScheme = Literal[
    "close_period",
    "base_period",
    "ma_special",
    "multi_period",
    "period_pair_float",
    "no_arg",
    "postprocess_only",
]


@dataclass(frozen=True)
class IndicatorSpec:
    """Registry entry describing one DSL indicator family."""

    func_name: str
    naming: NamingScheme
    default_base: str | None
    supports_post_process: bool
    always_post_process: bool
    supports_available_bars: bool
    compute: Callable[..., np.ndarray] | None


INDICATOR_REGISTRY: dict[str, IndicatorSpec] = {
    "ma": IndicatorSpec("ma", "close_period", None, True, False, True, _sma_2d),
    "ema": IndicatorSpec("ema", "close_period", None, True, False, False, _ema_2d),
    "rtema": IndicatorSpec("rtema", "close_period", None, True, False, False, realtest_ema_2d),
    "rma": IndicatorSpec("rma", "close_period", None, True, False, True, _rma_2d),
    "rsi": IndicatorSpec("rsi", "close_period", None, True, False, True, _rsi_wilder_2d),
    "rrsi": IndicatorSpec("rrsi", "postprocess_only", None, True, True, True, _rrsi_2d),
    "roc": IndicatorSpec("roc", "close_period", None, True, False, True, _roc_2d),
    "atr": IndicatorSpec("atr", "close_period", None, False, False, False, None),
    "adx": IndicatorSpec("adx", "close_period", None, False, False, False, None),
    "cci": IndicatorSpec("cci", "close_period", None, False, False, False, None),
    "highest": IndicatorSpec("highest", "base_period", "H", True, False, True, _roll_max_2d),
    "lowest": IndicatorSpec("lowest", "base_period", "L", True, False, True, _roll_min_2d),
    "stddev": IndicatorSpec("stddev", "base_period", "C", True, False, True, _stddev_2d),
    "variance": IndicatorSpec("variance", "base_period", "C", True, False, True, _variance_2d),
    "esd": IndicatorSpec("esd", "base_period", "C", True, False, False, _esd_2d),
    "stderr": IndicatorSpec("stderr", "base_period", "C", True, False, False, _stderr_2d),
    "sumsq": IndicatorSpec("sumsq", "base_period", "C", True, False, True, _sumsq_2d),
    "kurtosis": IndicatorSpec("kurtosis", "base_period", "C", True, False, True, _kurtosis_2d),
    "skewness": IndicatorSpec("skewness", "base_period", "C", True, False, True, _skewness_2d),
    "rsquared": IndicatorSpec("rsquared", "base_period", "C", True, False, False, _rsquared_2d),
    "percentrank": IndicatorSpec("percentrank", "base_period", "C", True, False, False, _percentrank_2d),
    "sum": IndicatorSpec("sum", "close_period", None, True, True, True, _roll_sum_2d),
    "avg": IndicatorSpec("avg", "close_period", None, True, True, True, _sma_2d),
    "macd": IndicatorSpec("macd", "multi_period", None, False, False, False, None),
    "macds": IndicatorSpec("macds", "multi_period", None, False, False, False, None),
    "macdh": IndicatorSpec("macdh", "multi_period", None, False, False, False, None),
    "stoc": IndicatorSpec("stoc", "multi_period", None, False, False, False, None),
    "ma_volume": IndicatorSpec("ma_volume", "ma_special", "V", False, False, True, _sma_2d),
    "ma_dollar": IndicatorSpec("ma_dollar", "ma_special", None, False, False, True, _sma_2d),
    "vwma": IndicatorSpec("vwma", "close_period", None, False, False, False, None),
    "wma": IndicatorSpec("wma", "close_period", None, False, False, False, None),
    "dema": IndicatorSpec("dema", "close_period", None, False, False, False, None),
    "tema": IndicatorSpec("tema", "close_period", None, False, False, False, None),
    "hma": IndicatorSpec("hma", "close_period", None, False, False, False, None),
    "kama": IndicatorSpec("kama", "close_period", None, False, False, False, None),
    "aema": IndicatorSpec("aema", "close_period", None, False, False, False, None),
    "zlema": IndicatorSpec("zlema", "close_period", None, False, False, False, None),
    "mfi": IndicatorSpec("mfi", "close_period", None, False, False, False, None),
    "willr": IndicatorSpec("willr", "close_period", None, False, False, False, None),
    "cmo": IndicatorSpec("cmo", "close_period", None, False, False, False, None),
    "tsi": IndicatorSpec("tsi", "multi_period", None, False, False, False, None),
    "trix": IndicatorSpec("trix", "multi_period", None, False, False, False, None),
    "ppo": IndicatorSpec("ppo", "multi_period", None, False, False, False, None),
    "uo": IndicatorSpec("uo", "multi_period", None, False, False, False, None),
    "natr": IndicatorSpec("natr", "close_period", None, False, False, False, None),
    "cmf": IndicatorSpec("cmf", "close_period", None, False, False, False, None),
    "hvol": IndicatorSpec("hvol", "close_period", None, False, False, False, None),
    "chaikinvol": IndicatorSpec("chaikinvol", "close_period", None, False, False, False, None),
    "eom": IndicatorSpec("eom", "close_period", None, False, False, False, None),
    "vo": IndicatorSpec("vo", "multi_period", None, False, False, False, None),
    "chaikinosc": IndicatorSpec("chaikinosc", "multi_period", None, False, False, False, None),
    "ker": IndicatorSpec("ker", "close_period", None, False, False, False, _ker_2d),
    "athc": IndicatorSpec("athc", "no_arg", None, False, False, False, _athc_2d),
    "bbtrend": IndicatorSpec("bbtrend", "period_pair_float", None, False, False, False, None),
    "bbpct": IndicatorSpec("bbpct", "period_pair_float", None, False, False, False, None),
    "bbwidth": IndicatorSpec("bbwidth", "period_pair_float", None, False, False, False, None),
    "bbtopf": IndicatorSpec("bbtopf", "postprocess_only", None, True, True, True, _bbtopf_2d),
    "bbbotf": IndicatorSpec("bbbotf", "postprocess_only", None, True, True, True, _bbbotf_2d),
    "bbpctf": IndicatorSpec("bbpctf", "postprocess_only", None, True, True, True, _bbpctf_2d),
    "bbwidthf": IndicatorSpec("bbwidthf", "postprocess_only", None, True, True, True, _bbwidthf_2d),
    "bbtrendf": IndicatorSpec("bbtrendf", "postprocess_only", None, True, True, True, _bbtrendf_2d),
    "aesd": IndicatorSpec("aesd", "postprocess_only", None, True, True, False, _aesd_2d),
    "crsi": IndicatorSpec("crsi", "multi_period", None, False, False, False, None),
    "slope": IndicatorSpec("slope", "base_period", "C", False, False, False, None),
    "median": IndicatorSpec("median", "base_period", "C", False, False, False, None),
    "linreg": IndicatorSpec("linreg", "base_period", "C", False, False, False, None),
    "dctop": IndicatorSpec("dctop", "close_period", None, False, False, False, None),
    "dcbot": IndicatorSpec("dcbot", "close_period", None, False, False, False, None),
    "dcmid": IndicatorSpec("dcmid", "close_period", None, False, False, False, None),
    "adl": IndicatorSpec("adl", "no_arg", None, False, False, False, None),
    "pvt": IndicatorSpec("pvt", "no_arg", None, False, False, False, None),
    "obv": IndicatorSpec("obv", "close_period", None, False, False, False, None),
}

INDICATOR_REGISTRY.update({name: IndicatorSpec(name, "postprocess_only", None, True,
    True, False, partial(realtest_series_2d, name)) for name in REALTEST_SERIES_FUNCTIONS})

_POSTPROCESS_ERROR_ONLY_FAMILIES: frozenset[str] = frozenset({"atr", "adx", "cci"})

_POSTPROCESS_FAMILIES: frozenset[str] = frozenset(
    name
    for name, spec in INDICATOR_REGISTRY.items()
    if spec.supports_post_process or name in _POSTPROCESS_ERROR_ONLY_FAMILIES
)


def _add_set_request(key: str, value: Any) -> dict[str, Any]:
    return {key: {value}}


def _add_nested_request(key: str, subkey: str, value: int) -> dict[str, Any]:
    return {key: {subkey: {int(value)}}}


def _is_var_name(node: Expr, name: str) -> bool:
    return isinstance(node, Variable) and str(node.name).upper() == name.upper()


def _is_price_volume_dollar_expr(node: Expr) -> bool:
    return (
        isinstance(node, BinOp)
        and node.op == "*"
        and ((_is_var_name(node.left, "V") and _is_var_name(node.right, "C"))
             or (_is_var_name(node.left, "C") and _is_var_name(node.right, "V")))
    )


def _base_source_name(node: Expr) -> str | None:
    if isinstance(node, Variable):
        base = str(node.name).upper()
        if base in OHLCV_BASES:
            return base
    return None


class AvailableBars(int):
    """A count written ``min(BarNum, n)``. Native RealTest evaluates a count per bar, so a
    window function reads the symbol's last min(BarNum, n) bars (available-bar windows,
    settled for Highest, Lowest, MA and PercentRank), and ROC's offset still needs n earlier
    bars, as with a plain n (native cases g_*_minbn, realtest_settlement_20261005_e2)."""


# Functions whose min(BarNum, n) count reads available-bar windows, and those for which it
# equals the plain count n. Any other function with that count is refused.
AVAILABLE_COUNT_WINDOWS = frozenset({"highest", "lowest", "ma", "rt_ma", "rt_percentrank"})
AVAILABLE_COUNT_AS_FIXED = frozenset({"roc"})


def _available_count_function(low: str, args: tuple[Expr, ...] | list[Expr]) -> bool:
    """Whether a call has a min(BarNum, n) count; raises for a function not settled natively."""
    if not any(isinstance(_period_value(arg), AvailableBars) for arg in args):
        return False
    if low not in AVAILABLE_COUNT_WINDOWS | AVAILABLE_COUNT_AS_FIXED:
        raise ValueError(
            f"{low}(..., min(BarNum, n)) is not supported: a count that changes per bar "
            "works only for Highest, Lowest, MA, PercentRank and ROC"
        )
    return low in AVAILABLE_COUNT_WINDOWS


def _period_value(node: Expr) -> int | None:
    if isinstance(node, FuncCall) and str(node.name).lower() in {"min", "rt_min"} and len(node.args) == 2:
        left, right = node.args
        period = (_period_value(right) if _is_bar_num_var(left)
                  else _period_value(left) if _is_bar_num_var(right) else None)
        return None if period is None else AvailableBars(period)
    if not isinstance(node, Number):
        return None
    value = float(node.value)
    if int(value) != value:
        return None
    return int(value)


def _is_bar_num_var(node: Expr) -> bool:
    return isinstance(node, Variable) and str(node.name).lower() in {"barnum", "bar_num"}


def _numeric_value(node: Expr) -> int | float | None:
    if not isinstance(node, Number):
        return None
    value = float(node.value)
    if int(value) == value:
        return int(value)
    return value


def _written_number(node: Expr) -> Expr:
    """``1 + 2`` as the number 3: a count may be written as arithmetic."""
    if not isinstance(node, BinOp) or node.op not in "+-*/":
        return node
    left, right = _written_number(node.left), _written_number(node.right)
    if not isinstance(left, Number) or not isinstance(right, Number) or node.op == "/" and not right.value:
        return node
    a, b = float(left.value), float(right.value)
    return Number({"+": a + b, "-": a - b, "*": a * b}[node.op] if node.op != "/" else a / b)


def _numeric_token(node: Expr) -> str | None:
    value = _numeric_value(node)
    if value is None:
        return None
    return str(value)


def ast_to_indicator_name(func_name: str, args: list[Expr]) -> str | None:
    """Map a DSL function-call AST to a precomputed indicator matrix name. A window
    function with a min(BarNum, n) count maps to the ``*_avail`` (available-bar) matrix."""

    name = _ast_to_indicator_name(func_name, args)
    if name is not None and _available_count_function(str(func_name).lower(), args):
        return f"{name}_avail"
    return name


def _ast_to_indicator_name(func_name: str, args: list[Expr]) -> str | None:
    low = str(func_name).lower()
    ta_name = ta_ast_to_matrix_name(low, args)
    if ta_name is not None:
        return ta_name
    if low in {"pdi", "mdi"} and len(args) == 1:
        period = _period_value(args[0])
        if period is None:
            return None
        return f"{low}_{period}"
    if low in {"sincehigh", "sincelow"}:
        if len(args) == 1:
            period = _period_value(args[0])
            if period is None:
                return None
            prefix = "since_high" if low == "sincehigh" else "since_low"
            return f"{prefix}_{period}"
        if len(args) == 2:
            expected = "H" if low == "sincehigh" else "L"
            if not _is_var_name(args[0], expected):
                return None
            period = _period_value(args[1])
            if period is None:
                return None
            prefix = "since_high" if low == "sincehigh" else "since_low"
            return f"{prefix}_{period}"
        return None
    if low == "correl" and len(args) == 3:
        left = _base_source_name(args[0])
        right = _base_source_name(args[1])
        period = _period_value(args[2])
        if left is None or right is None or period is None:
            return None
        return f"correl_{left}_{right}_{period}"
    if low in {"bbpct", "bbwidth", "bbtop", "bbbot"} and len(args) == 2:
        period = _period_value(args[0])
        mult_value = _numeric_value(args[1])
        if period is None or mult_value is None:
            return None
        return f"{low}_{period}_{float(mult_value)}"
    if low == "volrank":
        if len(args) == 1:
            period = _period_value(args[0])
            return f"vol_rank_{period}" if period is not None else None
        if len(args) == 2 and _is_var_name(args[0], "V"):
            period = _period_value(args[1])
            return f"vol_rank_{period}" if period is not None else None
        return None

    spec = INDICATOR_REGISTRY.get(low)
    if low == "stderr" and len(args) == 3:
        left = _base_source_name(args[0])
        right = _base_source_name(args[1])
        period = _period_value(args[2])
        if left is not None and right is not None and period is not None:
            return f"{low}_{left}_{right}_{period}"

    if spec is None or spec.always_post_process:
        if low in {"beta", "spearman"} and len(args) == 3:
            left = _base_source_name(args[0])
            right = _base_source_name(args[1])
            period = _period_value(args[2])
            if left is None or right is None or period is None:
                return None
            return f"{low}_{left}_{right}_{period}"
        if low in {"tr", "truerange"} and len(args) == 0:
            return "TR"
        if low == "stochrsi" and len(args) in {3, 4}:
            values = [_period_value(arg) for arg in args]
            if any(value is None for value in values):
                return None
            if len(values) == 3:
                values.append(values[2])
            return low + "_" + "_".join(str(int(value)) for value in values if value is not None)
        if low == "supertrend" and len(args) == 2:
            period = _period_value(args[0])
            mult_value = _numeric_value(args[1])
            if period is None or mult_value is None:
                return None
            return f"supertrend_{period}_{float(mult_value)}"
        if low == "sar" and len(args) == 2:
            left = _numeric_token(args[0])
            right_value = _numeric_value(args[1])
            if left is None or right_value is None:
                return None
            return f"sar_{left}_{float(right_value)}"
        if low in {"kctop", "kcbot", "kcmid"} and len(args) == 2:
            period = _period_value(args[0])
            mult_value = _numeric_value(args[1])
            if period is None or mult_value is None:
                return None
            return f"{low}_{period}_{float(mult_value)}"
        return None

    if spec.naming == "no_arg":
        return low if len(args) == 0 else None

    if low == "ma":
        if len(args) == 1:
            period = _period_value(args[0])
            return f"ma_{period}" if period is not None else None
        if len(args) == 2:
            period = _period_value(args[1])
            if period is None:
                return None
            if _is_price_volume_dollar_expr(args[0]):
                return f"ma_dollar_{period}"
            base = _base_source_name(args[0])
            if base == "V":
                return f"ma_volume_{period}"
            if base == "C":
                return f"ma_{period}"
        return None

    if spec.naming == "close_period":
        if len(args) == 1:
            period = _period_value(args[0])
            return f"{low}_{period}" if period is not None else None
        if len(args) == 2 and _is_var_name(args[0], "C"):
            period = _period_value(args[1])
            return f"{low}_{period}" if period is not None else None
        return None

    if spec.naming == "base_period":
        if len(args) == 1:
            period = _period_value(args[0])
            if period is None or spec.default_base is None:
                return None
            return f"{low}_{spec.default_base}_{period}"
        if len(args) == 2:
            base = _base_source_name(args[0])
            period = _period_value(args[1])
            if base is not None and period is not None:
                return f"{low}_{base}_{period}"
        return None

    if spec.naming == "period_pair_float":
        if len(args) != 3:
            return None
        left = _period_value(args[0])
        right = _period_value(args[1])
        mult_value = _numeric_value(args[2])
        if left is None or right is None or mult_value is None:
            return None
        return f"{low}_{left}_{right}_{float(mult_value)}"

    if spec.naming == "multi_period":
        values: list[int] = []
        for arg in args:
            period = _period_value(arg)
            if period is None:
                return None
            values.append(period)
        return low + "_" + "_".join(str(value) for value in values)

    return None


def indicator_name_to_request(name: str) -> dict[str, Any] | None:
    """Convert one flat indicator matrix name into a compute_indicators request."""

    low = str(name).lower()
    if low.endswith("_avail"):
        return indicator_name_to_request(str(name)[:-6])
    if ta_spec_from_matrix_name(name) is not None:
        return {"ta_names": {str(name)}}

    if low.startswith("vol_rank_"):
        period = low.removeprefix("vol_rank_")
        return _add_set_request("vol_rank", int(period)) if period.isdigit() else None

    if low in {"tr", "truerange"}:
        return {"truerange": True}

    if low in {"adl", "pvt"}:
        return {low: True}

    if low.startswith("pdi_") or low.startswith("mdi_") or low.startswith("di_plus_") or low.startswith("di_minus_"):
        period = low.rsplit("_", 1)[-1]
        return _add_set_request("adx", int(period)) if period.isdigit() else None

    if low.startswith("since_high_"):
        period = low.removeprefix("since_high_")
        return _add_set_request("since_high", int(period)) if period.isdigit() else None

    if low.startswith("since_low_"):
        period = low.removeprefix("since_low_")
        return _add_set_request("since_low", int(period)) if period.isdigit() else None

    if low.startswith(("bbpct_", "bbwidth_", "bbtop_", "bbmid_", "bbbot_")):
        # Lowering names Bollinger calls ``bbtop_20_2.0``; the bands share one request.
        parts = low.split("_", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            return None
        try:
            mult = float(parts[2].replace("_", "."))
        except ValueError:
            return None
        family = parts[0] if parts[0] in {"bbpct", "bbwidth"} else "bb"
        return _add_set_request(family, (int(parts[1]), mult))

    if low.startswith("beta_") or low.startswith("correl_"):
        parts = low.split("_")
        if len(parts) != 4 or parts[1].upper() not in OHLCV_BASES or parts[2].upper() not in OHLCV_BASES or not parts[3].isdigit():
            return None
        key = (parts[1].upper(), parts[2].upper())
        return {f"{parts[0]}_base": {key: {int(parts[3])}}}

    if low.startswith("percentrank_"):
        parts = low.split("_")
        if len(parts) != 3 or parts[1].upper() not in OHLCV_BASES or not parts[2].isdigit():
            return None
        return _add_nested_request("percentrank_base", parts[1].upper(), int(parts[2]))

    if low.startswith("spearman_"):
        parts = low.split("_")
        if len(parts) != 4 or parts[1].upper() not in OHLCV_BASES or parts[2].upper() not in OHLCV_BASES or not parts[3].isdigit():
            return None
        key = (parts[1].upper(), parts[2].upper())
        return {"spearman_base": {key: {int(parts[3])}}}

    if low.startswith("stderr_"):
        parts = low.split("_")
        if len(parts) == 4 and parts[1].upper() in OHLCV_BASES and parts[2].upper() in OHLCV_BASES and parts[3].isdigit():
            key = (parts[1].upper(), parts[2].upper())
            return {"stderr_pair_base": {key: {int(parts[3])}}}

    for prefix in ("supertrend", "sar", "kctop", "kcbot", "kcmid"):
        if low.startswith(prefix + "_"):
            parts = low.split("_", 2)
            if len(parts) != 3:
                return None
            try:
                left = float(parts[1])
                right = float(parts[2])
            except ValueError:
                return None
            key = "kc" if prefix in {"kctop", "kcbot", "kcmid"} else prefix
            left_num: int | float = int(left) if left.is_integer() else left
            return _add_set_request(key, (left_num, right))

    if low.startswith("stochrsi_"):
        parts = low.split("_")
        if len(parts) != 5 or not all(part.isdigit() for part in parts[1:]):
            return None
        return _add_set_request("stochrsi", tuple(int(part) for part in parts[1:]))

    if low.startswith("bbtrend_"):
        parts = low.split("_", 3)
        if len(parts) != 4 or not parts[1].isdigit() or not parts[2].isdigit():
            return None
        try:
            mult = float(parts[3])
        except ValueError:
            return None
        return _add_set_request("bbtrend", (int(parts[1]), int(parts[2]), mult))

    if low.startswith("trix_"):
        parts = low.split("_")
        if len(parts) not in {2, 3} or not all(part.isdigit() for part in parts[1:]):
            return None
        return _add_set_request("trix", tuple(int(part) for part in parts[1:]))

    if low.startswith("ma_volume_"):
        period = low.removeprefix("ma_volume_")
        return _add_set_request("ma_volume", int(period)) if period.isdigit() else None

    if low.startswith("ma_dollar_"):
        period = low.removeprefix("ma_dollar_")
        return _add_set_request("ma_dollar", int(period)) if period.isdigit() else None

    for func_name, spec in INDICATOR_REGISTRY.items():
        if spec.always_post_process or spec.naming == "ma_special":
            continue

        if spec.naming == "no_arg":
            if low == func_name:
                return {func_name: True}
            continue

        prefix = f"{func_name}_"
        if not low.startswith(prefix):
            continue
        parts = low.split("_")

        if spec.naming == "close_period":
            if len(parts) != 2 or not parts[1].isdigit():
                return None
            return _add_set_request(func_name, int(parts[1]))

        if spec.naming == "base_period":
            if len(parts) != 3 or parts[1].upper() not in OHLCV_BASES or not parts[2].isdigit():
                return None
            return _add_nested_request(f"{func_name}_base", parts[1].upper(), int(parts[2]))

        if spec.naming == "multi_period":
            if len(parts) not in {3, 4} or not all(part.isdigit() for part in parts[1:]):
                return None
            return _add_set_request(func_name, tuple(int(part) for part in parts[1:]))

    return None


def postprocess_signature(func_name: str, args: tuple[Expr, ...]) -> tuple[Expr, tuple[Any, ...]] | None:
    """Return the post-process signature if this call uses one."""

    low = str(func_name).lower()
    if low not in _POSTPROCESS_FAMILIES:
        return None

    if low in REALTEST_SERIES_FUNCTIONS:
        args = (args[0], *map(_written_number, args[1:]))
        if low in REALTEST_WINDOW_FUNCTIONS and len(args) in {4, 6}:
            return args[0], (_numeric_value(args[1]), *args[2:-1], _numeric_value(args[-1]))
        if low in REALTEST_WINDOW_FUNCTIONS and len(args) in {5, 7}:
            # A trailing EMA precision (percent) follows the available-bars flag.
            return args[0], (_numeric_value(args[1]), *args[2:-2], _numeric_value(args[-2]),
                             _numeric_value(args[-1]))
        if low in {'rt_ma', 'rt_sum', 'rt_percentrank'} and len(args) == 2:
            # A min(BarNum, n) count reads each symbol's own (physical, from C) bars.
            if _available_count_function(low, args):
                return args[0], (_period_value(args[1]), Variable('C'))
            if low in {'rt_ma', 'rt_sum'}:
                return args[0], (_numeric_value(args[1]), Variable('C'))
        if low == 'rt_cross' and len(args)==2:
            return args[0], (args[1],)
        if low in {'rt_whentrue', 'rt_sumsince'} and len(args)==4:
            return args[0], (args[1], _numeric_value(args[2]), _numeric_value(args[3]))
        if low in {'rt_peak','rt_peakbars','rt_trough','rt_troughbars'} and len(args) in {2,3}:
            return args[0], tuple(_numeric_value(a) for a in args[1:])
        if low == 'rt_sequence' and len(args)>=3:
            return args[1], (_numeric_value(args[0]), *args[2:])
        if low in {'rt_rankn','rt_percentrankn'} and len(args)==3:
            return args[1], (_numeric_value(args[0]), _numeric_value(args[2]), Variable('C'))
        if low in {'rt_yint','rt_slope','rt_linreg','rt_stderr'} and len(args)==3:
            return args[0], (args[1], _numeric_value(args[2]))
        if low == 'rt_hvol' and len(args)==3:
            return args[0], tuple(_numeric_value(a) for a in args[1:])
        if len(args)==2:
            return args[0], (_numeric_value(args[1]),)
        return None

    if low == "rrsi":
        if len(args) != 2:
            return None
        period = _period_value(args[0])
        if period is None or period < 1:
            return None
        return Variable("C"), (period, args[1])

    if low in {"bbtopf", "bbbotf", "bbpctf", "bbwidthf"}:
        if len(args) != 3:
            return None
        period = _period_value(args[1])
        mult = _numeric_value(args[2])
        if period is None or period < 1 or mult is None:
            return None
        return args[0], (period, float(mult))

    if low == "bbtrendf":
        if len(args) != 4:
            return None
        len1 = _period_value(args[1])
        len2 = _period_value(args[2])
        mult = _numeric_value(args[3])
        if len1 is None or len1 < 1 or len2 is None or len2 < 1 or mult is None:
            return None
        return args[0], (len1, len2, float(mult))

    if low == "aesd":
        if len(args) != 2:
            return None
        return args[0], (args[1],)

    if len(args) != 2:
        return None

    period = _period_value(args[1])
    if period is None or period < 1:
        return None
    if isinstance(period, AvailableBars) and not _available_count_function(low, args):
        period = int(period)
    return args[0], (period,)


# Windows over one symbol's history that do not already take its physical bars (rt_ma, rt_sum, rt_rankn,
# rt_percentrankn and the EMA/ATR/RSI/ADX windows do).
_OWN_BAR_SERIES = REALTEST_SERIES_FUNCTIONS - REALTEST_WINDOW_FUNCTIONS - {"rt_ma", "rt_sum", "rt_rankn", "rt_percentrankn"}


def apply_post_process(
    func_name: str,
    inner: np.ndarray,
    *params: Any,
    dtype: Any,
    use_available_bars: bool,
    roc_use_available_bars: bool = False,
    own: OwnRows | None = None,
) -> np.ndarray:
    """Apply a post-process transform to an already-evaluated matrix.

    ``own`` is the panel's own-bar index: Highest, Lowest, StdDev and ROC of a gappy symbol run
    over the bars it really has.
    """

    low = str(func_name).lower()
    spec = INDICATOR_REGISTRY.get(low)
    if spec is None:
        raise ValueError(f"unsupported post-process function: {func_name}")

    if spec.compute is None:
        if low in {"atr", "adx", "cci"}:
            period = params[0] if params else "?"
            raise ValueError(
                f"{low.upper()} requires H, L, and C as sources and cannot be applied "
                f"as a single-series rolling function. Use {low.upper()}({period}) "
                f"which reads the pre-computed indicator matrix."
            )
        raise ValueError(f"unsupported post-process function: {func_name}")

    np_dtype = np.dtype(dtype)
    available_count = any(isinstance(param, AvailableBars) for param in params)
    use_available_bars = roc_use_available_bars if low == "roc" else use_available_bars or available_count
    if low in REALTEST_SERIES_FUNCTIONS:
        if any(param is None for param in params):
            raise ValueError(f"RealTest {func_name} requires literal count/reversal/occurrence controls")
        kwargs = ({"use_available_bars": use_available_bars} if low in {"rt_ma", "rt_sum"}
                  else {"use_available_bars": True} if available_count else {})
        values = np.asarray(inner, dtype=np.float64)
        result = spec.compute(values, *params, dtype=np_dtype, **kwargs)
        if own is None or low not in _OWN_BAR_SERIES:
            return result
        for slot, j in enumerate(own.columns):  # the kernel over the bars this symbol really has
            rows = own.own(slot)
            bars = values[rows, j:j + 1]
            compact = tuple(param[rows, j:j + 1] if isinstance(param, np.ndarray) and param.ndim == 2 else param
                            for param in params)
            result[:, j] = np.nan
            result[rows, j] = spec.compute(bars, *compact, dtype=np_dtype, **kwargs)[:, 0]
        return result
    accepts_uab = "use_available_bars" in inspect.signature(spec.compute).parameters
    kwargs = {"use_available_bars": use_available_bars} if spec.supports_available_bars and accepts_uab else {}
    if own is not None and (low in {"highest", "lowest", "stddev", "roc"} or (low == "ma" and available_count)):
        return on_own_rows(lambda bars: spec.compute(bars, *params, np_dtype, **kwargs),
                           np.asarray(inner, dtype=np.float64), own,
                           None if low == "roc" else int(params[0]))
    if low == "aesd":
        if len(params) != 1:
            raise ValueError("AESD requires exactly one factor expression")
        factor = np.asarray(params[0], dtype=np.float64)
        return spec.compute(np.asarray(inner, dtype=np.float64), factor, np_dtype, **kwargs)
    return spec.compute(np.asarray(inner, dtype=np.float64), *params, np_dtype, **kwargs)
