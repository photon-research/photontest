from __future__ import annotations

import json
from dataclasses import dataclass
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd

from photontest.expr_ast import Expr, Number, Variable
from photontest._pandas_ta_compat import load_pandas_ta


_INPUT_PARAM_ALIASES = {
    "o": "open",
    "open": "open",
    "open_": "open",
    "h": "high",
    "high": "high",
    "high_": "high",
    "l": "low",
    "low": "low",
    "low_": "low",
    "c": "close",
    "close": "close",
    "close_": "close",
    "v": "volume",
    "volume": "volume",
    "volume_": "volume",
}

_TA_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "value": ("value", "val", "mid", "middle", "basis", "trend", "supert", "fisher"),
    "upper": ("upper", "top", "ub", "high", "kctop", "kcue", "bbu", "upperband"),
    "lower": ("lower", "bot", "bottom", "lb", "low", "kcbot", "kcle", "bbl", "lowerband"),
    "middle": ("middle", "mid", "basis", "kcmid", "kcbe", "bbm"),
    "osc": ("osc", "oscillator", "aroonosc"),
    "on": ("on", "sqzon", "squeezeon"),
    "off": ("off", "sqzoff", "squeezeoff"),
    "no": ("no", "sqzno", "squeezeno"),
    "long": ("long",),
    "short": ("short",),
    "tenkan": ("tenkan",),
    "kijun": ("kijun",),
    "senkoua": ("senkoua", "spana"),
    "senkoub": ("senkoub", "spanb"),
    "chikou": ("chikou",),
    "signal": ("signal", "sig", "macds"),
    "hist": ("hist", "histogram", "macdh"),
}

_TA_NATIVE_CANDLE_PATTERNS: frozenset[str] = frozenset({"inside"})
_TA_FORWARD_LOOKAHEAD_KWARGS: frozenset[str] = frozenset({"lookahead"})


@dataclass(frozen=True)
class TaSpec:
    name: str
    args: tuple[Any, ...]
    kwargs: tuple[tuple[str, Any], ...]
    field: str | None = None


def is_ta_function_name(name: str) -> bool:
    return str(name).lower().startswith("ta.")


def normalize_ta_expression_syntax(text: str) -> str:
    if "ta." not in text:
        return text

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] in {'"', "'"}:
            start, quote = i, text[i]
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            out.append(text[start:i])
            continue
        if not text.startswith("ta.", i):
            out.append(text[i])
            i += 1
            continue
        parsed = _parse_ta_call(text, i)
        if parsed is None:
            out.append(text[i])
            i += 1
            continue
        out.append(parsed)
        i = _parse_ta_call.end_pos
    return "".join(out)


def ta_ast_to_matrix_name(func_name: str, args: list[Expr]) -> str | None:
    spec = ta_spec_from_ast(func_name, args)
    if spec is None:
        return None
    spec = _canonicalize_ta_spec(spec)
    payload = json.dumps(
        {
            "args": list(spec.args),
            "kwargs": list(spec.kwargs),
            "field": spec.field,
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    return f"ta__{spec.name.lower()}__{payload.encode('utf-8').hex()}"


def ta_spec_from_matrix_name(name: str) -> TaSpec | None:
    low = str(name).lower()
    if not low.startswith("ta__"):
        return None
    parts = str(name).split("__", 2)
    if len(parts) != 3:
        return None
    _, ta_name, payload_hex = parts
    try:
        payload = json.loads(bytes.fromhex(payload_hex).decode("utf-8"))
    except Exception:
        return None
    args = tuple(payload.get("args", []))
    kwargs = tuple((str(k), v) for k, v in payload.get("kwargs", []))
    field = payload.get("field")
    return TaSpec(name=str(ta_name), args=args, kwargs=kwargs, field=str(field) if field else None)


def ta_spec_from_ast(func_name: str, args: list[Expr]) -> TaSpec | None:
    low = str(func_name).lower()
    if not low.startswith("ta."):
        return None
    parts = low.split(".")
    if len(parts) not in {2, 3}:
        return None
    field = parts[2] if len(parts) == 3 else None
    decoded_args: list[Any] = []
    decoded_kwargs: list[tuple[str, Any]] = []
    for arg in args:
        if isinstance(arg, Number):
            value = float(arg.value)
            decoded_args.append(int(value) if int(value) == value else value)
            continue
        if isinstance(arg, Variable):
            decoded = _decode_placeholder(arg.name)
            if decoded is None:
                return None
            kind, value = decoded
            if kind == "arg":
                decoded_args.append(value)
                continue
            if kind == "kw":
                kw_name, kw_value = value
                decoded_kwargs.append((kw_name, kw_value))
                continue
        return None
    return TaSpec(name=parts[1], args=tuple(decoded_args), kwargs=tuple(decoded_kwargs), field=field)


def compute_ta_matrix(
    matrix_name: str,
    *,
    O: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    V: np.ndarray,
    np_dtype: np.dtype,
) -> np.ndarray:
    spec = ta_spec_from_matrix_name(matrix_name)
    if spec is None:
        raise ValueError(f"Invalid ta matrix name: {matrix_name}")
    support_error = ta_call_support_error(spec.name, list(spec.args) + list(spec.kwargs))
    if support_error is not None:
        raise ValueError(support_error)
    argument_error = ta_call_argument_error(spec.name, list(spec.args) + list(spec.kwargs))
    if argument_error is not None:
        raise ValueError(argument_error)
    try:
        pta = load_pandas_ta()
    except ImportError as exc:
        raise ValueError("ta.* requires pandas-ta-classic to be installed (pip install pandas-ta-classic)") from exc

    func = getattr(pta, spec.name, None)
    if func is None:
        raise ValueError(f"Unknown ta indicator: ta.{spec.name}")

    d, n = C.shape
    out = np.full((d, n), np.nan, dtype=np_dtype)
    sig = signature(func)
    requires_volume = any(_canonical_input_name(param.name) == "volume" for param in sig.parameters.values())
    dsl_order = [
        param.name
        for param in sig.parameters.values()
        if param.kind.name not in {"VAR_POSITIONAL", "VAR_KEYWORD"}
        and _canonical_input_name(param.name) is None
    ]
    bound_kwargs = dict(spec.kwargs)

    for col in range(n):
        call_kwargs: dict[str, Any] = {}
        series_map = {
            "open": pd.Series(O[:, col], dtype=np.float64),
            "high": pd.Series(H[:, col], dtype=np.float64),
            "low": pd.Series(L[:, col], dtype=np.float64),
            "close": pd.Series(C[:, col], dtype=np.float64),
            "volume": pd.Series(V[:, col], dtype=np.float64),
        }
        if requires_volume and not _series_has_valid_volume(series_map["volume"]):
            continue
        for param in sig.parameters.values():
            canonical = _canonical_input_name(param.name)
            if canonical is not None:
                call_kwargs[param.name] = series_map[canonical]

        pos_index = 0
        for param_name in dsl_order:
            if param_name in bound_kwargs:
                call_kwargs[param_name] = bound_kwargs[param_name]
                continue
            if pos_index < len(spec.args):
                call_kwargs[param_name] = spec.args[pos_index]
                pos_index += 1
        result = func(**call_kwargs)
        selected = _select_ta_output(spec.name, result, field=spec.field)
        arr = np.asarray(selected, dtype=np.float64).reshape(-1)
        out[:, col] = arr.astype(np_dtype, copy=False)
    return out


def ta_indicator_exists(name: str) -> bool:
    try:
        pta = load_pandas_ta()
    except ImportError:
        return False
    return getattr(pta, str(name).lower(), None) is not None


def ta_call_support_error(func_name: str, args: list[Any] | tuple[Any, ...] | None = None) -> str | None:
    low = str(func_name).lower()
    args = list(args or ())
    if low == "cdl_pattern":
        pattern = None
        if args:
            first = args[0]
            if isinstance(first, str):
                pattern = first.strip().strip('"\'').lower()
        if pattern not in _TA_NATIVE_CANDLE_PATTERNS and not _ta_lib_available():
            return (
                "ta.cdl_pattern(...) requires TA-Lib for non-native candle patterns; "
                "install TA-Lib or use the currently validated native pattern: inside"
            )
    for raw in args:
        if not (isinstance(raw, tuple) and len(raw) == 2):
            continue
        key, value = raw
        if str(key).strip().lower() not in _TA_FORWARD_LOOKAHEAD_KWARGS:
            continue
        if bool(value):
            return "ta.* lookahead mode is not supported on the public Photon path"
    return None


def split_top_level_args(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is not None:
            current.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {'"', "'"}:
            quote = ch
            current.append(ch)
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def find_ta_field_ranges(expr: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < len(expr):
        if not expr.startswith("ta.", i):
            i += 1
            continue
        start = i
        _ = start
        i += 3
        while i < len(expr) and (expr[i].isalnum() or expr[i] == "_"):
            i += 1
        while i < len(expr) and expr[i].isspace():
            i += 1
        if i >= len(expr) or expr[i] != "(":
            continue
        end = _find_matching_paren(expr, i)
        if end is None:
            continue
        j = end + 1
        while j < len(expr) and expr[j].isspace():
            j += 1
        if j < len(expr) and expr[j] == ".":
            field_start = j + 1
            field_end = field_start
            while field_end < len(expr) and (expr[field_end].isalnum() or expr[field_end] == "_"):
                field_end += 1
            if field_end > field_start:
                ranges.append((field_start, field_end))
                i = field_end
                continue
        i = end + 1
    return ranges


def _canonical_input_name(name: str) -> str | None:
    return _INPUT_PARAM_ALIASES.get(str(name).strip().lower())


def _ta_func_signature(name: str):
    try:
        pta = load_pandas_ta()
    except ImportError:
        return None
    func = getattr(pta, str(name).lower(), None)
    if func is None:
        return None
    return signature(func)


def _ta_call_params(name: str) -> tuple[Any | None, list[Any], bool]:
    sig = _ta_func_signature(name)
    if sig is None:
        return None, [], False
    dsl_params: list[Any] = []
    accepts_var_kwargs = False
    for param in sig.parameters.values():
        if param.kind.name == "VAR_KEYWORD":
            accepts_var_kwargs = True
            continue
        if param.kind.name == "VAR_POSITIONAL":
            continue
        if _canonical_input_name(param.name) is None:
            dsl_params.append(param)
    return sig, dsl_params, accepts_var_kwargs


def ta_call_argument_error(func_name: str, args: list[Any] | tuple[Any, ...] | None = None) -> str | None:
    _sig, dsl_params, accepts_var_kwargs = _ta_call_params(func_name)
    if not dsl_params and _sig is None:
        return None

    positional_args: list[Any] = []
    keyword_args: dict[str, Any] = {}
    for raw in list(args or ()):
        if isinstance(raw, tuple) and len(raw) == 2:
            key = str(raw[0]).strip()
            if not key:
                return f"ta.{func_name} keyword argument names must be non-empty"
            if key in keyword_args:
                return f"ta.{func_name} received duplicate keyword argument '{key}'"
            keyword_args[key] = raw[1]
            continue
        positional_args.append(raw)

    if len(positional_args) > len(dsl_params):
        return (
            f"ta.{func_name} accepts at most {len(dsl_params)} positional argument(s), "
            f"got {len(positional_args)}"
        )

    positionally_bound = {param.name for param in dsl_params[: len(positional_args)]}
    duplicate_bound = sorted(positionally_bound & set(keyword_args))
    if duplicate_bound:
        return f"ta.{func_name} got multiple values for argument '{duplicate_bound[0]}'"

    allowed_keywords = {param.name for param in dsl_params}
    if not accepts_var_kwargs:
        unknown_keywords = sorted(set(keyword_args) - allowed_keywords)
        if unknown_keywords:
            allowed_preview = ", ".join(param.name for param in dsl_params)
            return (
                f"ta.{func_name} does not accept keyword argument '{unknown_keywords[0]}'. "
                f"Allowed keywords: {allowed_preview}"
            )

    missing_required = [
        param.name
        for param in dsl_params[len(positional_args) :]
        if param.default is param.empty and param.name not in keyword_args
    ]
    if missing_required:
        return f"ta.{func_name} is missing required argument '{missing_required[0]}'"
    return None


def _build_ta_call_kwargs(
    spec: TaSpec,
    *,
    sig: Any,
    series_map: dict[str, pd.Series],
) -> dict[str, Any]:
    _sig, dsl_params, accepts_var_kwargs = _ta_call_params(spec.name)
    del _sig
    call_kwargs: dict[str, Any] = {}
    for param in sig.parameters.values():
        canonical = _canonical_input_name(param.name)
        if canonical is not None:
            call_kwargs[param.name] = series_map[canonical]

    if len(spec.args) > len(dsl_params):
        raise ValueError(
            f"ta.{spec.name} accepts at most {len(dsl_params)} positional argument(s), got {len(spec.args)}"
        )

    for arg, param in zip(spec.args, dsl_params):
        call_kwargs[param.name] = arg

    declared_names = set(sig.parameters)
    for key, value in spec.kwargs:
        if key in call_kwargs:
            raise ValueError(f"ta.{spec.name} got multiple values for argument '{key}'")
        if key not in declared_names and not accepts_var_kwargs:
            allowed_preview = ", ".join(param.name for param in dsl_params)
            raise ValueError(
                f"ta.{spec.name} does not accept keyword argument '{key}'. Allowed keywords: {allowed_preview}"
            )
        call_kwargs[key] = value

    missing_required = [
        param.name
        for param in dsl_params[len(spec.args) :]
        if param.default is param.empty and param.name not in call_kwargs
    ]
    if missing_required:
        raise ValueError(f"ta.{spec.name} is missing required argument '{missing_required[0]}'")
    return call_kwargs


def _canonicalize_ta_spec(spec: TaSpec) -> TaSpec:
    try:
        pta = load_pandas_ta()
    except ImportError:
        return spec
    func = getattr(pta, spec.name, None)
    if func is None:
        return spec
    _sig, dsl_params, _accepts_var_kwargs = _ta_call_params(spec.name)
    dsl_order = [param.name for param in dsl_params]
    kwargs = dict(spec.kwargs)
    ordered_args = list(spec.args)
    for param_name in dsl_order[len(ordered_args):]:
        if param_name not in kwargs:
            break
        ordered_args.append(kwargs.pop(param_name))
    if kwargs:
        remaining = tuple(sorted(kwargs.items()))
    else:
        remaining = ()
    return TaSpec(name=spec.name, args=tuple(ordered_args), kwargs=remaining, field=spec.field)


def _parse_ta_call(text: str, start: int) -> str | None:
    idx = start + 3
    name_start = idx
    while idx < len(text) and (text[idx].isalnum() or text[idx] == "_"):
        idx += 1
    if idx == name_start:
        return None
    name = text[name_start:idx]
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text) or text[idx] != "(":
        return None
    end = _find_matching_paren(text, idx)
    if end is None:
        return None
    raw_args = text[idx + 1:end]
    field = None
    j = end + 1
    while j < len(text) and text[j].isspace():
        j += 1
    if j < len(text) and text[j] == ".":
        field_start = j + 1
        field_end = field_start
        while field_end < len(text) and (text[field_end].isalnum() or text[field_end] == "_"):
            field_end += 1
        if field_end > field_start:
            field = text[field_start:field_end].lower()
            j = field_end
    _parse_ta_call.end_pos = j
    hoisted = _normalize_explicit_input_wrapped_ta_call(name.lower(), raw_args, field)
    if hoisted is not None:
        return hoisted
    normalized_args = _normalize_arg_tokens(raw_args)
    func_name = f"ta.{name.lower()}"
    if field:
        func_name += f".{field}"
    return f"{func_name}({normalized_args})"


_parse_ta_call.end_pos = 0


def _normalize_arg_tokens(arg_text: str) -> str:
    items = split_top_level_args(arg_text)
    normalized: list[str] = []
    for item in items:
        if not item:
            continue
        eq_idx = _find_top_level_equals(item)
        if eq_idx is not None:
            key = item[:eq_idx].strip()
            value = item[eq_idx + 1 :].strip()
            encoded = _encode_kwarg_placeholder(key, value)
            normalized.append(encoded)
            continue
        normalized.append(_encode_arg_token(item))
    return ", ".join(normalized)


def _normalize_explicit_input_wrapped_ta_call(name: str, raw_args: str, field: str | None) -> str | None:
    sig = _ta_func_signature(name)
    if sig is None:
        return None

    items = split_top_level_args(raw_args)
    if not items:
        return None

    positional_items: list[str] = []
    for item in items:
        if _find_top_level_equals(item) is not None:
            return None
        positional_items.append(item)

    params = [
        param
        for param in sig.parameters.values()
        if param.kind.name not in {"VAR_POSITIONAL", "VAR_KEYWORD"}
    ]
    seen_wrappers: list[tuple[str, tuple[str, ...]]] = []
    consumed = 0
    for param, item in zip(params, positional_items):
        canonical = _canonical_input_name(param.name)
        if canonical is None:
            break
        parsed = _parse_explicit_input_arg(item)
        if parsed is None:
            break
        wrapper, base_name = parsed
        if _base_to_canonical_input(base_name) != canonical:
            break
        consumed += 1
        if wrapper is not None:
            seen_wrappers.append(wrapper)
    if consumed == 0:
        return None

    remaining_positionals = positional_items[consumed:]
    normalized_args = _normalize_arg_tokens(", ".join(remaining_positionals)) if remaining_positionals else ""
    inner = f"ta.{name}"
    if field:
        inner += f".{field}"
    inner += f"({normalized_args})"

    if not seen_wrappers:
        return inner
    first_wrapper = seen_wrappers[0]
    if any(wrapper != first_wrapper for wrapper in seen_wrappers[1:]):
        return None
    return _render_timeframe_wrapper(first_wrapper, inner)


def _parse_explicit_input_arg(token: str) -> tuple[tuple[str, tuple[str, ...]] | None, str] | None:
    stripped = token.strip()
    base = stripped.upper()
    if base in {"O", "H", "L", "C", "V"}:
        return (None, base)

    wrapped = _parse_timeframe_wrapper_call(stripped)
    if wrapped is None:
        return None
    wrapper, inner = wrapped
    inner_base = inner[0].strip().upper() if inner else ""
    if inner_base not in {"O", "H", "L", "C", "V"}:
        return None
    return (wrapper, inner_base)


def _parse_timeframe_wrapper_call(token: str) -> tuple[tuple[str, tuple[str, ...]], tuple[str, ...]] | None:
    stripped = token.strip()
    open_idx = stripped.find("(")
    if open_idx <= 0 or not stripped.endswith(")"):
        return None
    name = stripped[:open_idx].strip()
    low = name.lower()
    if low not in {"daily", "hourly", "weekly", "tf"}:
        return None
    inner_text = stripped[open_idx + 1 : -1]
    parts = tuple(part.strip() for part in split_top_level_args(inner_text))
    if low == "tf":
        if len(parts) < 2:
            return None
        return ((name, (parts[0], *parts[2:])), (parts[1],))
    if not parts:
        return None
    return ((name, tuple(parts[1:])), (parts[0],))


def _render_timeframe_wrapper(wrapper: tuple[str, tuple[str, ...]], inner_expr: str) -> str:
    name, extras = wrapper
    if name.lower() == "tf" and extras:
        parts = [extras[0], inner_expr]
        parts.extend(extras[1:])
        return f"{name}({', '.join(parts)})"
    parts = [inner_expr]
    parts.extend(extras)
    return f"{name}({', '.join(parts)})"


def _base_to_canonical_input(base_name: str) -> str | None:
    return {
        "O": "open",
        "H": "high",
        "L": "low",
        "C": "close",
        "V": "volume",
    }.get(str(base_name).upper())


def _find_top_level_equals(text: str) -> int | None:
    depth = 0
    quote: str | None = None
    for idx, ch in enumerate(text):
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in {'"', "'"}:
            quote = ch
            continue
        if ch == "(":
            depth += 1
            continue
        if ch == ")":
            depth -= 1
            continue
        if ch == "=" and depth == 0:
            return idx
    return None


def _encode_arg_token(token: str) -> str:
    stripped = token.strip()
    parsed = _parse_literal_value(stripped)
    if parsed is None:
        return stripped
    kind, value = parsed
    if kind == "number":
        return stripped
    if kind == "bool":
        return f"__ta_arg_bool__{str(value).lower()}"
    return f"__ta_arg_str__{str(value).encode('utf-8').hex()}"


def _encode_kwarg_placeholder(key: str, raw_value: str) -> str:
    parsed = _parse_literal_value(raw_value)
    if parsed is None:
        raise ValueError(f"ta.* keyword argument '{key}' must use a numeric, boolean, or quoted string literal")
    kind, value = parsed
    key_hex = key.strip().lower().encode("utf-8").hex()
    if kind == "number":
        return f"__ta_kw__{key_hex}__num__{raw_value.strip().replace('.', '_dot_').replace('-', '_neg_')}"
    if kind == "bool":
        return f"__ta_kw__{key_hex}__bool__{str(value).lower()}"
    return f"__ta_kw__{key_hex}__str__{str(value).encode('utf-8').hex()}"


def _decode_placeholder(name: str) -> tuple[str, Any] | None:
    token = str(name)
    if token.startswith("__ta_arg_str__"):
        return ("arg", bytes.fromhex(token.removeprefix("__ta_arg_str__")).decode("utf-8"))
    if token.startswith("__ta_arg_bool__"):
        return ("arg", token.removeprefix("__ta_arg_bool__") == "true")
    if token.startswith("__ta_kw__"):
        parts = token.split("__")
        if len(parts) != 5:
            return None
        _, ta_kw, key_hex, kind, payload = parts
        if ta_kw != "ta_kw":
            return None
        key = bytes.fromhex(key_hex).decode("utf-8")
        if kind == "num":
            value_str = payload.replace("_neg_", "-").replace("_dot_", ".")
            value = float(value_str)
            if int(value) == value:
                value = int(value)
            return ("kw", (key, value))
        if kind == "bool":
            return ("kw", (key, payload == "true"))
        if kind == "str":
            return ("kw", (key, bytes.fromhex(payload).decode("utf-8")))
        return None
    return None


def _parse_literal_value(text: str) -> tuple[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    if lower in {"true", "false"}:
        return ("bool", lower == "true")
    if (stripped[0] == stripped[-1]) and stripped[0] in {'"', "'"}:
        return ("string", stripped[1:-1])
    try:
        value = float(stripped)
    except ValueError:
        return None
    return ("number", int(value) if int(value) == value else value)


def _find_matching_paren(text: str, start: int) -> int | None:
    depth = 0
    quote: str | None = None
    for idx in range(start, len(text)):
        ch = text[idx]
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in {'"', "'"}:
            quote = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _ta_lib_available() -> bool:
    try:
        import talib  # type: ignore
    except Exception:
        return False
    return talib is not None


def _series_has_valid_volume(series: pd.Series) -> bool:
    values = np.asarray(series, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return False
    return bool(np.any(values[finite] != 0.0))


def _single_output_field_error(name: str, field: str) -> ValueError:
    return ValueError(
        f"ta.{name} does not expose field '{field}'. Single-output indicators use no field accessor"
    )


def _select_ta_output(name: str, result: Any, *, field: str | None) -> pd.Series:
    if isinstance(result, pd.Series):
        if field is not None:
            raise _single_output_field_error(name, field)
        return result
    if isinstance(result, pd.DataFrame):
        if result.shape[1] == 1:
            if field is not None:
                raise _single_output_field_error(name, field)
            return result.iloc[:, 0]
        if field is None:
            raise ValueError(f"ta.{name} returns multiple outputs; use a field accessor")
        selected = _match_field_column(result, field)
        if selected is None:
            public_fields = _available_public_fields(result)
            cols = ", ".join(str(c) for c in result.columns[:8])
            if public_fields:
                public = ", ".join(public_fields)
                raise ValueError(
                    f"ta.{name} has no field '{field}'. Available fields: {public}. Available columns: {cols}"
                )
            raise ValueError(f"ta.{name} has no field '{field}'. Available columns: {cols}")
        return result[selected]
    if isinstance(result, np.ndarray):
        return pd.Series(result)
    return pd.Series(np.asarray(result))


def _match_field_column(frame: pd.DataFrame, field: str, *, allow_fallback: bool = True) -> str | None:
    canonical = _normalize_token(field)
    candidates = [canonical]
    candidates.extend(_normalize_token(value) for value in _TA_FIELD_ALIASES.get(canonical, ()))
    norm_to_col = {_normalize_token(str(col)): str(col) for col in frame.columns}
    for candidate in candidates:
        exact = norm_to_col.get(candidate)
        if exact is not None:
            return exact
    for candidate in candidates:
        for norm, col in norm_to_col.items():
            if candidate and candidate in norm:
                return col
    if allow_fallback and canonical in {"value", "middle"} and len(frame.columns) >= 1:
        return str(frame.columns[0])
    return None


def _available_public_fields(frame: pd.DataFrame) -> list[str]:
    public_fields: list[str] = []
    for canonical in _TA_FIELD_ALIASES:
        if _match_field_column(frame, canonical, allow_fallback=False) is not None:
            public_fields.append(canonical)
    if not public_fields and len(frame.columns) == 1:
        return ["value"]
    return public_fields


def _normalize_token(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())
