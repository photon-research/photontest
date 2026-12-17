# SPDX-License-Identifier: MIT
"""Script-level outside columns: ``Column(...)`` Data items and ``@pt.column`` functions.

A script column is an ordinary feature provider whose builder path is
``SCRIPT_COLUMN_BUILDER``. Its JSON config carries the alias, the trusted target
function, the chosen output and the user's parameters, so script columns reuse the
one feature-provider path and every caller can recognise them by builder path.

This module must stay import-light: live code imports ``SCRIPT_COLUMN_BUILDER``.

The user function is called as ``fn(bars, **params)``. ``bars`` has lazy ``O``, ``H``, ``L``,
``C`` and ``V`` attributes, each a read-only dates x symbols float DataFrame on calendar rows
(missing bars are NaN), cut at the test end, with only the symbols that have a close by then.
It returns a dict of output name to DataFrame on the same labels (one declared output may be
returned as a bare DataFrame). Labels are checked and aligned before conversion, the first
``warmup`` own bars of each symbol become missing, and rows after the test end, the made-up
bar of an Orders run and symbols not shown are missing.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import keyword
import marshal
import os
import re
from typing import Any, Callable, Mapping

import numpy as np

from photontest.feature_providers import FeatureProviderDefinition, FeatureProviderError

#: Builder path every script column spec uses (``{"path": SCRIPT_COLUMN_BUILDER, "config": {...}}``).
SCRIPT_COLUMN_BUILDER = "photontest.columns:script_column_provider"
#: Entry-point group through which installed packages offer trusted column functions.
COLUMN_ENTRY_POINT_GROUP = "photontest.columns"
#: Comma-separated module names the user trusts for ``Column(...)`` targets.
TRUSTED_COLUMN_MODULES_ENV = "PHOTONTEST_TRUSTED_COLUMN_MODULES"
#: Keywords of ``Column(...)`` that are never passed to the user function.
RESERVED_COLUMN_KEYWORDS = ("out", "causal_check")

# Config keys of a script column spec (all JSON-serialisable):
#   alias:        the Data item name, as authored ("MomZ")
#   target:       "module:function" of a @pt.column function
#   out:          the output name to read, or None when the function declares one output
#   params:       dict of keyword parameters passed to the function (sorted keys)
#   causal_check: "on" (default) or "off"

_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
_ALIAS = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_BAR_KEYS = ("O", "H", "L", "C", "V")
# A live version archive's copy of a local column module (photontest_live.version_archive).
_ARCHIVED = re.compile(r"_photontest_live_v_[0-9a-f]{64}\.(.+)")


@dataclass(frozen=True)
class ColumnInfo:
    """What ``@pt.column`` records on a function (``fn.__photontest_column__``)."""

    outputs: tuple[str, ...]
    #: Own bars each symbol needs before the output is valid: an int, or a function that takes
    #: some of the column function's parameters by name and returns one.
    warmup: int | Callable[..., int] = 0


def is_script_column_spec(spec: Any) -> bool:
    """True for a raw mapping, a NormalizedFeatureProviderSpec or a LoadedFeatureProvider of a script column."""
    path = None
    if isinstance(spec, Mapping):
        path = spec.get("path") or spec.get("builder")
    else:
        inner = getattr(spec, "spec", spec)
        path = getattr(inner, "builder_path", None)
    return str(path or "").strip() == SCRIPT_COLUMN_BUILDER


def script_column_aliases(feature_providers: Any) -> list[str]:
    """Aliases of the script columns in an ``options["feature_providers"]`` value, in order. Never imports."""
    if feature_providers in (None, ""):
        return []
    items = [feature_providers] if isinstance(feature_providers, (str, Mapping)) else list(feature_providers)
    aliases: list[str] = []
    for item in items:
        if isinstance(item, Mapping) and is_script_column_spec(item):
            aliases.append(str((item.get("config") or {}).get("alias") or ""))
    return aliases


def _valid_warmup(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


def _output_names(outputs: Any) -> tuple[str, ...]:
    items = [outputs] if isinstance(outputs, str) else list(outputs)
    names: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"@pt.column outputs must be text names, not {item!r}")
        if not item.strip():
            raise ValueError("@pt.column outputs must be non-empty names")
        if item in names:
            raise ValueError(f"@pt.column output {item!r} is declared more than once")
        names.append(item)
    if not names:
        raise ValueError("@pt.column needs at least one non-empty output name")
    return tuple(names)


def column(outputs: Any = None, *, warmup: int | Callable[..., int] = 0
           ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark ``fn(bars, **params)`` as a trusted column function.

    ``outputs`` is a name or a list of names; without it the one output is named after the function.
    ``warmup`` is the number of each symbol's own bars before the output is valid, or a function
    that takes parameters by name and returns it, e.g. ``warmup=lambda lookback=60: lookback``.
    It gets the run's value of each parameter it names (the column function's default when the
    script does not set it).
    The function is returned unchanged, so it stays directly callable.
    """
    if callable(outputs) and not isinstance(outputs, str):  # bare @pt.column
        return column(None, warmup=warmup)(outputs)
    if not callable(warmup) and not _valid_warmup(warmup):
        raise ValueError(f"@pt.column warmup must be a whole number of bars >= 0 or a function of the "
                         f"parameters, not {warmup!r}")
    names = None if outputs is None else _output_names(outputs)

    def mark(fn: Callable[..., Any]) -> Callable[..., Any]:
        info = ColumnInfo(outputs=names or (fn.__name__,), warmup=warmup if callable(warmup) else int(warmup))
        try:
            fn.__photontest_column__ = info
        except (AttributeError, TypeError):
            raise TypeError(f"@pt.column cannot mark {fn!r}; wrap it in a Python function") from None
        return fn

    return mark


def _spec_problems(alias: str, target: Any, out: Any, params: Mapping[str, Any], causal_check: Any) -> list[str]:
    where = f"Column '{alias}'"
    problems: list[str] = []
    if not isinstance(target, str) or not _TARGET.fullmatch(target.strip()):
        problems.append(f"{where}: the target must be quoted 'module:function' text, not {target!r}")
    if out is not None and (not isinstance(out, str) or not out.strip()):
        problems.append(f"{where}: out must be a non-empty output name, not {out!r}")
    if causal_check not in ("on", "off"):
        problems.append(f'{where}: causal_check must be "on" or "off", not {causal_check!r}')
    try:
        json.dumps(dict(params), sort_keys=True)
    except (TypeError, ValueError):
        problems.append(f"{where}: parameters must be JSON values (numbers, text, true/false, null or lists of "
                        "these)")
    return problems


def _spec(alias: str, target: str, out: str | None, params: Mapping[str, Any], causal_check: str) -> dict[str, Any]:
    return {"path": SCRIPT_COLUMN_BUILDER,
            "config": {"alias": alias, "target": target.strip(), "out": out,
                       "params": {key: params[key] for key in sorted(params)}, "causal_check": causal_check}}


def Column(target: str, out: str | None = None, *, alias: str | None = None,
           causal_check: str = "on", **params: Any) -> Mapping[str, Any]:
    """Python API: a script column spec to put in ``options["feature_providers"]``.

    ``alias`` is the name formulas read; it defaults to ``out``, else the function name. The target
    module is not imported here: the run trust-checks and resolves it when it loads its providers.
    """
    alias = str(alias if alias is not None else (out or str(target).rpartition(":")[2]))
    problems = _spec_problems(alias, target, out, params, causal_check) or column_alias_problems(alias)
    if problems:
        raise FeatureProviderError("; ".join(problems))
    return _spec(alias, target, out, params, causal_check)


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted_name(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


def _plain_number(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _param_value(node: ast.AST, context: Mapping[str, Any]) -> tuple[Any, str | None]:
    """A parameter value: a literal, a list of them, or a name from the static numeric context."""
    if isinstance(node, (ast.List, ast.Tuple)):
        values = []
        for item in node.elts:
            value, problem = _param_value(item, context)
            if problem:
                return None, problem
            values.append(value)
        return values, None
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (bool, int, float, str))):
        return node.value, None
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)):
        return (-node.operand.value if isinstance(node.op, ast.USub) else node.operand.value), None
    name = _dotted_name(node)
    if name is not None:
        if name.casefold() in context:
            return _plain_number(context[name.casefold()]), None
        return None, f"{name} is not a Parameters name"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.casefold() == "ensemble":
        return None, "Ensemble(...) cannot be used inside Column(...); give one value or a Parameters name"
    return None, "must be a number, quoted text, a list, or a Parameters name (no formulas)"


def _is_column_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.casefold() == "column"


def parse_column_item(name: str, text: str, static_context: Mapping[str, Any] | None = None
                      ) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse the value of a ``Name: Column(...)`` Data item into a spec mapping, or errors. Never imports.

    The spec equals ``Column(target, out, alias=name, causal_check=..., **params)``. Parameter values
    are literals or names from ``static_context`` (Parameters, matched case-insensitively). The alias
    name rules are not checked here (``column_alias_problems``).
    """
    alias = str(name)
    where = f"Column '{alias}'"
    source = str(text).strip()
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        for word in re.findall(r"([A-Za-z_]\w*)\s*=(?!=)", source):
            if keyword.iskeyword(word):
                return None, [f"{where}: parameter name '{word}' is a Python keyword, which a Python function "
                              "cannot take; rename the parameter"]
        return None, [f"{where}: Column(...) is not valid: {exc.msg}"]
    call = tree.body
    if not _is_column_call(call):
        if any(_is_column_call(node) for node in ast.walk(tree)):
            return None, [f"{where}: Column(...) must be a whole Data item; do the arithmetic in another Data "
                          f"item that reads {alias}"]
        return None, [f'{where}: expected Column("module:function", ...)']
    errors: list[str] = []
    target = None
    if len(call.args) != 1 or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
        errors.append(f"{where}: Column needs exactly one quoted 'module:function' before its keywords")
    else:
        target = call.args[0].value
    context = {str(key).casefold(): value for key, value in (static_context or {}).items()}
    out: str | None = None
    causal_check = "on"
    params: dict[str, Any] = {}
    seen: set[str] = set()
    for item in call.keywords:
        if item.arg is None:
            errors.append(f"{where}: **mapping is not allowed; write each keyword as name = value")
            continue
        if item.arg in seen:
            errors.append(f"{where}: keyword '{item.arg}' is given more than once")
            continue
        seen.add(item.arg)
        value = item.value
        if item.arg == "out":
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.strip():
                out = value.value
            else:
                errors.append(f'{where}: out must be a quoted output name, for example out = "z"')
        elif item.arg == "causal_check":
            if isinstance(value, ast.Constant) and value.value in ("on", "off"):
                causal_check = value.value
            else:
                errors.append(f'{where}: causal_check must be "on" or "off" (quoted)')
        elif item.arg == "alias":
            errors.append(f"{where}: alias is not a script keyword; the Data item name is the column's name")
        else:
            resolved, problem = _param_value(value, context)
            if problem:
                errors.append(f"{where}: {item.arg} = {ast.unparse(value)}: {problem}")
            else:
                params[item.arg] = resolved
    if errors:
        return None, errors
    problems = _spec_problems(alias, target, out, params, causal_check)
    if problems:
        return None, problems
    return _spec(alias, target, out, params, causal_check), []


def column_alias_problems(alias: str, library_names: Any = ()) -> list[str]:
    """Reasons an alias cannot name a script column (reserved names, prefixes, collisions).

    The union of the Rust glue's provider collision sets (prices, calendar, synthesized and
    indicator names, ``*_avail``) and the names the Rust lowering reads before an input column
    (``SD*``, ``Info*``, ``_rt_*``, ``T.*``, ``S.*``, position, symbol-info and runtime names), plus
    ``library_names`` (Library and Data items, compared case-insensitively).
    """
    from photontest.dsl_field_contract import REALTEST_RUNTIME_NAMES, REALTEST_STATISTIC_SERIES_NAMES
    from photontest.engine.rust import lower
    from photontest.engine.rust.spec import _provider_collisions

    name = str(alias)
    low = name.lower()
    quoted = f"'{name}'"
    if not _ALIAS.fullmatch(name) or len(name) > 80:
        return [f"{quoted} must use letters, digits, dots and underscores, begin with a letter or underscore and be "
                "at most 80 characters"]
    problems: list[str] = []
    if low in {str(item).lower() for item in library_names or ()}:
        problems.append(f"{quoted} already names a Library or Data item")
    if _provider_collisions((name,), _NoLibrary):
        problems.append(f"{quoted} is a built-in price, calendar or indicator name")
    elif lower._SHORTHAND_INDICATOR.fullmatch(low):
        problems.append(f"{quoted} reads as an indicator shorthand (like MA20)")
    for prefix, meaning in (("sd", "a portfolio statistic"), ("info", "symbol info"), ("_rt_", "symbol info"),
                            ("t.", "a trade field"), ("s.", "a strategy statistic")):
        if low.startswith(prefix):
            problems.append(f"{quoted} starts with {prefix!r}, which formulas read as {meaning}")
            break
    builtin = (lower._POSITION_NAMES | lower._SYMBOL_INFO_NAMES | set(lower._FILL_MEMORY) | {"fillfraction"}
               | {item.lower() for item in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES}
               | set(lower._runtime_classes()))
    if low in builtin:
        problems.append(f"{quoted} is a built-in position, symbol or portfolio name")
    return problems


class _NoLibrary:
    """The ``norm`` argument of the Rust glue's collision check with no Library and no risk multipliers."""

    library: tuple = ()
    options: dict = {}


def _column_entry_points() -> Any:
    return importlib.metadata.entry_points(group=COLUMN_ENTRY_POINT_GROUP)


def column_trust(target: str) -> bool:
    """True when the module of ``module:function`` is trusted. Never imports.

    A module is trusted when an installed package offers a function of it in the ``photontest.columns``
    entry-point group, or when it is listed (exact module name) in ``PHOTONTEST_TRUSTED_COLUMN_MODULES``.
    A live version's archived copy (``_photontest_live_v_<ref>.<module>``) is trusted as its original module.
    """
    module = str(target or "").partition(":")[0].strip()
    archived = _ARCHIVED.fullmatch(module)
    if archived:
        module = archived.group(1)
    if not module:
        return False
    if any(str(getattr(entry_point, "value", "") or "").partition(":")[0].strip() == module
           for entry_point in _column_entry_points()):
        return True
    return module in {item.strip() for item in os.environ.get(TRUSTED_COLUMN_MODULES_ENV, "").split(",")}


def _resolve(where: str, target: str) -> tuple[Callable[..., Any], ColumnInfo]:
    module_name, _, attr = target.partition(":")
    if not column_trust(target):
        raise FeatureProviderError(
            f"{where}: module '{module_name}' is not trusted. Install it with a '{COLUMN_ENTRY_POINT_GROUP}' entry "
            f"point, or list it in {TRUSTED_COLUMN_MODULES_ENV}")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise FeatureProviderError(f"{where}: cannot import '{module_name}': {type(exc).__name__}: {exc}") from exc
    fn = getattr(module, attr, None)
    if fn is None:
        raise FeatureProviderError(f"{where}: module '{module_name}' has no function '{attr}'")
    info = getattr(fn, "__photontest_column__", None)
    if not isinstance(info, ColumnInfo):
        raise FeatureProviderError(f"{where}: {target} is not marked with @pt.column")
    return fn, info


def _resolved_params(fn: Callable[..., Any], params: Mapping[str, Any], where: str, target: str) -> dict[str, Any]:
    """The parameters the function will see, defaults filled in (refuses ones it does not take)."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(params)
    try:
        bound = signature.bind(None, **params)
    except TypeError as exc:
        raise FeatureProviderError(
            f"{where}: {target} does not take these parameters ({', '.join(sorted(params)) or 'none'}): {exc}"
        ) from None
    bound.apply_defaults()
    resolved: dict[str, Any] = {}
    for position, (pname, value) in enumerate(bound.arguments.items()):
        kind = signature.parameters[pname].kind
        if position == 0 or kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        if kind is inspect.Parameter.VAR_KEYWORD:
            resolved.update(value)
        else:
            resolved[pname] = value
    return resolved


def _pass_identity(fn: Callable[..., Any], target: str, out: str, resolved: Mapping[str, Any], warmup: int) -> bytes:
    """What a remembered look-ahead pass is keyed on, besides the data: the settings, the parameters the function
    gets (defaults filled in), its code and the bytes of its source file. Empty, so never remembered, when the
    function has no source file or these cannot be recorded."""
    try:
        path = inspect.getsourcefile(fn)
        if not path:
            return b""
        with open(path, "rb") as handle:
            source = handle.read()
        settings = json.dumps({"target": target, "out": out, "params": dict(resolved), "warmup": warmup},
                              sort_keys=True)
        return b"\0".join((settings.encode(), marshal.dumps(fn.__code__), source))
    except (AttributeError, OSError, TypeError, ValueError):
        return b""


def _named(fn: Callable[..., Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of ``values`` that ``fn`` takes by name (all of them when it takes ``**kwargs``)."""
    try:
        accepted = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return dict(values)
    if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in accepted):
        return dict(values)
    names = {item.name for item in accepted
             if item.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    return {key: value for key, value in values.items() if key in names}


def script_column_provider(config: Mapping[str, Any]) -> Any:
    """Feature-provider builder for one script column (returns a FeatureProviderDefinition).

    Trust is checked before the target is imported. The provider is named after the alias, outputs
    only the alias and never moves the test start (``history_bars_required = 0``). It is live-capable: live
    and paper recompute it from the logged bars in every step like any feature provider (their activation
    refuses ``causal_check = "off"``).
    """
    cfg = dict(config or {})
    alias = str(cfg.get("alias") or "")
    where = f"Column '{alias}'"
    target, out = cfg.get("target"), cfg.get("out")
    params = dict(cfg.get("params") or {})
    causal_check = cfg.get("causal_check", "on")
    problems = _spec_problems(alias, target, out, params, causal_check) or column_alias_problems(alias)
    if problems:
        raise FeatureProviderError("; ".join(problems))
    target = target.strip()
    fn, info = _resolve(where, target)
    if out is None:
        if len(info.outputs) != 1:
            raise FeatureProviderError(f"{where}: {target} declares {len(info.outputs)} outputs "
                                       f"({', '.join(info.outputs)}); choose one with out = \"...\"")
        out = info.outputs[0]
    elif out not in info.outputs:
        raise FeatureProviderError(f"{where}: {target} has no output '{out}'; it declares {', '.join(info.outputs)}")
    warmup = info.warmup
    resolved = _resolved_params(fn, params, where, target)
    if callable(warmup):
        try:
            warmup = warmup(**_named(warmup, resolved))
        except Exception as exc:
            raise FeatureProviderError(f"{where}: the warmup function of {target} failed: "
                                       f"{type(exc).__name__}: {exc}") from exc
    if not _valid_warmup(warmup):
        raise FeatureProviderError(f"{where}: the warmup of {target} must be a whole number of bars >= 0, "
                                   f"not {warmup!r}")
    compute = _column_compute(alias, target, fn, out, len(info.outputs) == 1, params, int(warmup), causal_check,
                              _pass_identity(fn, target, out, resolved, int(warmup)))
    return FeatureProviderDefinition(name=alias, outputs=(alias,), compute=compute, live_support="supported",
                                     history_bars_required=0)


class _Bars:
    """Read-only bars for a column function: ``O``, ``H``, ``L``, ``C``, ``V`` DataFrames (dates x symbols), lazy."""

    __slots__ = ("_load",)

    def __init__(self, load: Callable[[str], Any]) -> None:
        object.__setattr__(self, "_load", load)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("bars is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("bars is read-only")

    O = property(lambda self: self._load("O"), doc="Opens (dates x symbols).")
    H = property(lambda self: self._load("H"), doc="Highs (dates x symbols).")
    L = property(lambda self: self._load("L"), doc="Lows (dates x symbols).")
    C = property(lambda self: self._load("C"), doc="Closes (dates x symbols).")
    V = property(lambda self: self._load("V"), doc="Volumes (dates x symbols); an error when the data has none.")

    def __repr__(self) -> str:
        return "<column bars: O, H, L, C, V>"


def _no_volume(where: str) -> FeatureProviderError:
    return FeatureProviderError(f"{where}: the column reads bars.V, but the data has no volume")


def _bar_frame(where: str, key: str, matrices: Mapping[str, Any], stop: int, seen: np.ndarray, index: Any,
               symbols: list[str]) -> Any:
    """One price field as a read-only float64 DataFrame copy of the rows up to the test end and the ``seen`` symbol
    columns. Reads by [] only (no probing)."""
    import pandas as pd

    try:
        raw = matrices[key]
    except KeyError:
        if key == "V":
            raise _no_volume(where) from None
        raise FeatureProviderError(f"{where}: the bars have no {key} prices") from None
    values = np.asarray(raw)[:stop, seen].astype(np.float64)
    if key == "V" and not np.any(values[np.isfinite(values)] > 0):
        raise _no_volume(where)
    values.flags.writeable = False
    return pd.DataFrame(values, index=index, columns=symbols, copy=False)


def _aligned(where: str, target: str, frame: Any, index: Any, symbols: list[str]) -> np.ndarray:
    """The returned table as float64 on the bars' rows and symbols: labels checked first, then aligned by label."""
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise FeatureProviderError(f"{where}: {target} must return a pandas DataFrame (dates x symbols), "
                                   f"not {type(frame).__name__}")
    rows = frame.index
    if not isinstance(rows, pd.DatetimeIndex):
        raise FeatureProviderError(f"{where}: the returned rows must be the bars' dates, not {type(rows).__name__}")
    if (rows.tz is None) != (index.tz is None):
        raise FeatureProviderError(f"{where}: the returned dates have timezone {rows.tz} but the bars have "
                                   f"{index.tz}; keep the bars' dates")
    if rows.tz is not None:
        rows = rows.tz_convert(index.tz)
    if rows.has_duplicates:
        raise FeatureProviderError(f"{where}: the returned table has date {rows[rows.duplicated()][0]} more than once")
    if frame.columns.has_duplicates:
        duplicate = frame.columns[frame.columns.duplicated()][0]
        raise FeatureProviderError(f"{where}: the returned table has symbol {duplicate!r} more than once")
    extra_rows = rows.difference(index)
    if len(extra_rows):
        raise FeatureProviderError(f"{where}: the returned table has date {extra_rows[0]} that is not in the bars")
    known = set(symbols)
    extra_symbols = [label for label in frame.columns if label not in known]
    if extra_symbols:
        raise FeatureProviderError(f"{where}: the returned table has symbol {extra_symbols[0]!r} that is not in "
                                   "the bars")
    aligned = frame.set_axis(rows, axis=0).reindex(index=index, columns=symbols)
    try:
        return aligned.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    except (TypeError, ValueError) as exc:
        raise FeatureProviderError(f"{where}: the returned values must be numbers ({exc})") from None


def _check_key(identity: bytes, inputs: Mapping[str, Any], index: Any, symbols: list[str]) -> str:
    digest = hashlib.blake2b(identity, digest_size=20)
    digest.update(np.ascontiguousarray(index.asi8))
    digest.update(f"{index.tz}|{index.unit}|".encode() + "\0".join(symbols).encode())
    for key, frame in inputs.items():
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(frame.to_numpy()))
    return digest.hexdigest()


def _check_causal(alias: str, run: Callable[..., Any], inputs: Mapping[str, Any], full: np.ndarray, warmup: int,
                  key: str) -> None:
    """Hand-off to the look-ahead checks, looked up at call time."""
    from photontest import causal_check

    causal_check.check_column(alias, run, inputs, full, warmup, key)


def _column_compute(alias: str, target: str, fn: Callable[..., Any], out: str, single: bool,
                    params: Mapping[str, Any], warmup: int, causal_check: str, identity: bytes) -> Callable[..., Any]:
    """The provider's ``compute(cache, matrices, context)``. It reads only ``cache.all_dates``,
    ``cache.symbols``, ``matrices[k]`` for the price fields it needs and ``context["options"]``,
    which keeps it valid on the Rust glue's restricted views.

    The function sees the rows up to the test end and only the symbols with a close in them, in the full run and in
    each look-ahead rerun (a symbol listed later is not known yet); the others get missing values.
    ``identity`` keys a remembered look-ahead pass (``_pass_identity``); empty means never remembered."""
    where = f"Column '{alias}'"

    def evaluate(load: Callable[[str], Any], index: Any, symbols: list[str]) -> np.ndarray:
        try:
            result = fn(_Bars(load), **params)
        except FeatureProviderError:
            raise
        except Exception as exc:
            raise FeatureProviderError(f"{where} ({target}) failed: {type(exc).__name__}: {exc}") from exc
        if isinstance(result, Mapping):
            if out not in result:
                raise FeatureProviderError(f"{where}: {target} returned no output '{out}' (it returned "
                                           f"{', '.join(map(str, result)) or 'nothing'})")
            result = result[out]
        elif not single:
            raise FeatureProviderError(f"{where}: {target} declares several outputs, so it must return a dict of "
                                       "output name to DataFrame")
        values = _aligned(where, target, result, index, symbols)
        # Missing before each symbol's first bar (warm-up 0 too) and for its first `warmup` own bars.
        own_bars = np.cumsum(np.isfinite(load("C").to_numpy()), axis=0)
        values[own_bars <= warmup] = np.nan
        return values

    def compute(cache: Any, matrices: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, np.ndarray]:
        import pandas as pd

        from photontest.bar_context import build_period_selected_mask
        from photontest.engine import orders_mode

        dates = pd.DatetimeIndex(cache.all_dates)
        symbols = [str(symbol) for symbol in cache.symbols]
        close = np.asarray(matrices["C"])
        options = (context or {}).get("options") or {}
        selected = np.flatnonzero(build_period_selected_mask(
            dates, analysis_end=options.get("analysis_end"), end_date=options.get("end_date")))
        stop = int(selected[-1]) + 1 if selected.size else 0
        orders = orders_mode._ACTIVE.get()
        if orders is not None and orders.timestamp is not None:
            # An Orders run appended one made-up next bar after the last real row (orders_mode.prepare_run).
            stop = min(stop, len(dates) - 1)
        index = dates[:stop]
        seen = np.flatnonzero(np.isfinite(close[:stop]).any(axis=0))
        names = [symbols[j] for j in seen]
        inputs: dict[str, Any] = {}

        def load(key: str) -> Any:
            if key not in inputs:
                inputs[key] = _bar_frame(where, key, matrices, stop, seen, index, names)
            return inputs[key]

        full = evaluate(load, index, names)
        if causal_check != "off":
            for key in ("O", "H", "L", "C"):
                load(key)
            checked = {key: inputs[key] for key in _BAR_KEYS if key in inputs}

            def run(subset: Mapping[str, Any]) -> np.ndarray:
                rows = subset["C"]
                shown = np.isfinite(rows.to_numpy(dtype=np.float64)).any(axis=0)

                def load_subset(key: str) -> Any:
                    if key not in subset:
                        raise _no_volume(where) if key == "V" else FeatureProviderError(f"{where}: no {key} bars")
                    return subset[key].loc[:, shown]

                values = np.full(rows.shape, np.nan, dtype=np.float64)
                values[:, shown] = evaluate(load_subset, pd.DatetimeIndex(rows.index),
                                            [str(label) for label in rows.columns[shown]])
                return values

            key = _check_key(identity, checked, index, names) if identity else ""
            _check_causal(alias, run, checked, full, warmup, key)
        values = np.full(close.shape, np.nan, dtype=np.float64)
        values[:stop, seen] = full
        return {alias: values}

    return compute


__all__ = [
    "COLUMN_ENTRY_POINT_GROUP",
    "Column",
    "ColumnInfo",
    "RESERVED_COLUMN_KEYWORDS",
    "SCRIPT_COLUMN_BUILDER",
    "TRUSTED_COLUMN_MODULES_ENV",
    "column",
    "column_alias_problems",
    "column_trust",
    "is_script_column_spec",
    "parse_column_item",
    "script_column_aliases",
    "script_column_provider",
]
