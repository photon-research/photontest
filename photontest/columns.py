# SPDX-License-Identifier: MIT
"""Script-level outside columns: ``Column(...)`` Data items and ``@pt.column`` functions.

A script column is an ordinary feature provider whose builder path is
``SCRIPT_COLUMN_BUILDER``. Its JSON config carries the alias, the trusted target
function, the chosen output and the user's parameters, so script columns reuse the
one feature-provider path and every caller can recognise them by builder path.

This module must stay import-light: live code imports ``SCRIPT_COLUMN_BUILDER``.

The user function is called as ``fn(bars, **params)``. ``bars`` has lazy ``O``, ``H``, ``L``,
``C`` and ``V`` attributes, each a read-only dates x symbols float DataFrame on calendar rows
(missing bars are NaN), cut at the test end, with only the symbols that have a close by then;
``bars.tf(size, fn)`` reads coarser finished bars (``photontest.bar_clock``);
``bars["Name"]`` reads a declared extra input (a loaded data column) the same way, or, for a name in the run's
``series`` option, a dated series that is not a symbol as a pandas Series (``photontest.series``).
It returns a dict of output name to DataFrame on the same labels (one declared output may be
returned as a bare DataFrame). Labels are checked and aligned before conversion, rows where the symbol has no
bar and the first ``warmup`` own bars of each symbol (a weights book: rows) become missing (per output when the warm-up
is given per output),
and rows after the test end, the made-up bar of an Orders run and symbols not shown are missing.

All ``Column(...)`` items of one run that name the same function with the same resolved parameters share one
evaluation and one look-ahead check, which compares every output the run reads.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import difflib
from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import importlib.abc
import importlib.util
import inspect
import json
import keyword
import marshal
import os
from pathlib import Path
import re
import sys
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
#: The package of agent-written column modules: ``<folder>/agent_columns/<name>.py``, imported as
#: ``agent_columns.<name>``. Trusted only in a process that called ``trust_agent_folder`` (``photontest-mcp
#: --python-dir``).
AGENT_PACKAGE = "agent_columns"

# Config keys of a script column spec (all JSON-serialisable):
#   alias:        the Data item name, as authored ("MomZ")
#   target:       "module:function" of a @pt.column function
#   out:          the output name to read, or None when the function declares one output
#   params:       dict of keyword parameters passed to the function (sorted keys)
#   causal_check: "on", "off", or None (default: off in backtests, on in live and paper)
#   tree:         instead of target, a weights tree spec (photontest.tree._spec: a script's Node sections), or the
#                 t.book(...) record itself when pt.weights got one built in this process (not JSON: it runs here only,
#                 so saving it, a script and a live deployment cannot carry it)

_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
_ALIAS = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_BAR_KEYS = ("O", "H", "L", "C", "V")
# A live version archive's copy of a local column module (photontest_live.version_archive).
_ARCHIVED = re.compile(r"_photontest_live_v_[0-9a-f]{64}\.(.+)")
#: An agent module's own name: one identifier (letters, digits, underscores, a letter first, at most 64 characters).
AGENT_MODULE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
#: The resolved ``<folder>/agent_columns`` this process trusts, or None (the default). Set only by
#: ``trust_agent_folder``; never by a script, a config or an environment variable.
_agent_package_dir: Path | None = None


@dataclass(frozen=True)
class ColumnInfo:
    """What ``@pt.column`` records on a function (``fn.__photontest_column__``)."""

    outputs: tuple[str, ...]
    #: Own bars each symbol needs before the output is valid: an int, a mapping of output name to int, or a
    #: function that takes some of the column function's parameters by name and returns one of these.
    warmup: int | Mapping[str, int] | Callable[..., Any] = 0
    #: Extra loaded data columns (not O, H, L, C, V) the function reads as ``bars["Name"]``.
    inputs: tuple[str, ...] = ()
    #: Outputs that read history from the start on purpose: the short-history check skips them.
    full_history: tuple[str, ...] = ()
    #: Bytes that identify everything the function runs, for a remembered look-ahead pass, when its own code and
    #: source file do not (a tree built from other functions); b"" means never remembered.
    identity: Callable[[], bytes] | None = None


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


def _warmup_problem(value: Any, outputs: tuple[str, ...]) -> str | None:
    """Why ``value`` is not a warm-up (a whole number, or one per output), or None."""
    if isinstance(value, Mapping):
        if set(value) != set(outputs):
            return f"a warm-up per output must name exactly the outputs {', '.join(outputs)}, not {sorted(value)}"
        bad = [key for key, item in value.items() if not _valid_warmup(item)]
        return f"the warm-up of {bad[0]!r} must be a whole number of bars >= 0" if bad else None
    return None if _valid_warmup(value) else f"the warm-up must be a whole number of bars >= 0, not {value!r}"


def column(outputs: Any = None, *, warmup: int | Mapping[str, int] | Callable[..., Any] = 0, inputs: Any = (),
           full_history: Any = False) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark ``fn(bars, **params)`` as a trusted column function.

    ``outputs`` is a name or a list of names; without it the one output is named after the function.
    ``warmup`` is the number of each symbol's own bars before the output is valid, a mapping of output name
    to that number, or a function that takes parameters by name and returns either, e.g.
    ``warmup=lambda lookback=60: lookback``. It gets the run's value of each parameter it names (the column
    function's default when the script does not set it).
    ``inputs`` names extra loaded data columns (not O, H, L, C, V) the function reads as ``bars["Name"]``.
    ``full_history`` (True for every output, or a list of outputs) marks outputs that read history from the
    start on purpose (a drawdown from the running peak): the short-history check skips them; the cut and
    future-change checks still run.
    The function is returned unchanged, so it stays directly callable.
    """
    if callable(outputs) and not isinstance(outputs, str):  # bare @pt.column
        return column(None, warmup=warmup, inputs=inputs, full_history=full_history)(outputs)
    if not callable(warmup) and not isinstance(warmup, Mapping) and not _valid_warmup(warmup):
        raise ValueError(f"@pt.column warmup must be a whole number of bars >= 0, one per output or a function of "
                         f"the parameters, not {warmup!r}")
    names = None if outputs is None else _output_names(outputs)
    extra = (inputs,) if isinstance(inputs, str) else tuple(inputs)
    for item in extra:
        if not isinstance(item, str) or not item.strip() or item in _BAR_KEYS:
            raise ValueError(f"@pt.column inputs must name loaded data columns other than O, H, L, C, V, not {item!r}")

    def mark(fn: Callable[..., Any]) -> Callable[..., Any]:
        declared = names or (fn.__name__,)
        if isinstance(warmup, Mapping):
            problem = _warmup_problem(warmup, declared)
            if problem:
                raise ValueError(f"@pt.column: {problem}")
        if full_history is True:
            whole = declared
        elif full_history is False:
            whole = ()
        else:
            whole = (full_history,) if isinstance(full_history, str) else tuple(full_history)
            unknown = [item for item in whole if item not in declared]
            if unknown:
                raise ValueError(f"@pt.column full_history names {unknown[0]!r}, which is not an output")
        info = ColumnInfo(outputs=declared, inputs=extra, full_history=whole,
                          warmup=warmup if callable(warmup) or isinstance(warmup, Mapping) else int(warmup))
        try:
            fn.__photontest_column__ = info
        except (AttributeError, TypeError):
            raise TypeError(f"@pt.column cannot mark {fn!r}; wrap it in a Python function") from None
        return fn

    return mark


def is_book(value: Any) -> bool:
    """Whether ``value`` is a ``t.book(...)`` record."""
    from photontest.tree._book import Book

    return isinstance(value, Book)


def _spec_problems(alias: str, target: Any, out: Any, params: Mapping[str, Any], causal_check: Any,
                   tree: Any = None) -> list[str]:
    where = f"Column '{alias}'"
    problems: list[str] = []
    if tree is not None:
        if not is_book(tree) and (not isinstance(tree, Mapping) or not isinstance(tree.get("nodes"), list)):
            problems.append(f"{where}: tree must be a tree spec (a mapping with a list of nodes), not {tree!r}")
    elif not isinstance(target, str) or not _TARGET.fullmatch(target.strip()):
        problems.append(f"{where}: the target must be quoted 'module:function' text, not {target!r}")
    if out is not None and (not isinstance(out, str) or not out.strip()):
        problems.append(f"{where}: out must be a non-empty output name, not {out!r}")
    if causal_check not in (None, "on", "off"):
        problems.append(f'{where}: causal_check must be "on" or "off", not {causal_check!r}')
    try:
        json.dumps(dict(params), sort_keys=True)
    except (TypeError, ValueError):
        problems.append(f"{where}: parameters must be JSON values (numbers, text, true/false, null or lists of "
                        "these)")
    return problems


def _spec(alias: str, target: str, out: str | None, params: Mapping[str, Any],
          causal_check: str | None) -> dict[str, Any]:
    return {"path": SCRIPT_COLUMN_BUILDER,
            "config": {"alias": alias, "target": target.strip(), "out": out,
                       "params": {key: params[key] for key in sorted(params)}, "causal_check": causal_check}}


def tree_column_spec(alias: str, tree: Any, out: str, params: Mapping[str, Any] | None = None,
                     causal_check: str | None = None) -> dict[str, Any]:
    """A script column spec of a weights book, read at ``out``: ``tree`` is a tree spec (``photontest.tree._spec``) or a
    ``t.book(...)`` record."""
    params = dict(params or {})
    problems = _spec_problems(alias, None, out, params, causal_check, tree) or column_alias_problems(alias)
    if problems:
        raise FeatureProviderError("; ".join(problems))
    return {"path": SCRIPT_COLUMN_BUILDER,
            "config": {"alias": alias, "out": out,
                       "tree": tree if is_book(tree) else json.loads(json.dumps(dict(tree))),
                       "params": {key: params[key] for key in sorted(params)}, "causal_check": causal_check}}


def resolve_column_spec(where: str, config: Mapping[str, Any]) -> tuple[Callable[..., Any], ColumnInfo, str]:
    """A script column spec's function, its marks and its label: the target, or for a tree spec ``tree:`` and a digest
    of the spec (it keys the live weights log, so two trees of one run stay apart); ``t.book(...)`` for a record."""
    tree = config.get("tree")
    if tree is None:
        target = str(config.get("target") or "").strip()
        return (*_resolve(where, target), target)
    from photontest.tree._spec import column_from_spec

    try:
        fn = column_from_spec(tree)
    except FeatureProviderError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise FeatureProviderError(f"{where}: {type(exc).__name__}: {exc}") from None
    if is_book(tree):
        return fn, fn.__photontest_column__, "t.book(...)"
    digest = hashlib.sha256(json.dumps(tree, sort_keys=True, default=repr).encode()).hexdigest()[:16]
    return fn, fn.__photontest_column__, f"tree:{digest}"


def column_spec_targets(config: Mapping[str, Any]) -> list[str]:
    """Every ``module:NAME`` a script column spec runs: its target, or each leaf and user block of its tree (and of its
    script parts' own scripts). Never imports."""
    tree = config.get("tree")
    if tree is None:
        target = str(config.get("target") or "").strip()
        return [target] if target else []
    found: list[str] = []

    def blocks(items: Any) -> None:
        found.extend(str(item.get("block")) for item in items or () if ":" in str(item.get("block") or ""))

    def visit(item: Mapping[str, Any]) -> None:
        blocks([item.get("combine") or {}, *(item.get("overlays") or ())])
        for part in item.get("parts") or ():
            if "script" in part:  # the modules a script part's own Nodes and Columns run
                found.extend(str(target) for target in part["script"].get("targets") or ())
            else:
                visit(part["node"]) if "node" in part else found.append(str(part.get("leaf")))

    if isinstance(tree, Mapping):
        for item in tree.get("nodes") or ():
            visit(item)
        blocks(tree.get("event_overlays"))
    return list(dict.fromkeys(found))


def Column(target: str, out: str | None = None, *, alias: str | None = None,
           causal_check: str | None = None, **params: Any) -> Mapping[str, Any]:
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
    causal_check: str | None = None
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
    In a process started with ``photontest-mcp --python-dir``, ``agent_columns.<name>`` is trusted while its file
    is a plain file (no link) inside the folder's ``agent_columns`` package (``agent_module_file``).
    """
    module = str(target or "").partition(":")[0].strip()
    if agent_module_file(module) is not None:
        return True
    archived = _ARCHIVED.fullmatch(module)
    if archived:
        module = archived.group(1)
    if not module:
        return False
    if any(str(getattr(entry_point, "value", "") or "").partition(":")[0].strip() == module
           for entry_point in _column_entry_points()):
        return True
    return module in {item.strip() for item in os.environ.get(TRUSTED_COLUMN_MODULES_ENV, "").split(",")}


def trust_agent_folder(folder: str | os.PathLike[str]) -> Path:
    """Trust the agent-written modules in ``folder/agent_columns`` for ``Column(...)`` in this process.

    Only ``photontest-mcp --python-dir`` calls this, at start. Creates the folder and the package if missing and
    loads the package straight from it (the folder never goes on ``sys.path``, so nothing else in it can shadow an
    import, and an ``agent_columns`` elsewhere on the path is never used). Refuses a package folder or
    ``__init__.py`` that is a link, and a package of that name already loaded from elsewhere. Returns the package
    folder."""
    global _agent_package_dir
    root = Path(folder).expanduser().resolve()
    package = root / AGENT_PACKAGE
    package.mkdir(parents=True, exist_ok=True)
    init = package / "__init__.py"
    if package.is_symlink() or init.is_symlink():
        raise ValueError(f"--python-dir: {package} must be a plain folder with a plain __init__.py, not a link")
    if not init.exists():
        init.write_text('"""Column modules written through the PhotonTest MCP server (--python-dir)."""\n',
                        encoding="utf-8")
    loaded = sys.modules.get(AGENT_PACKAGE)
    if loaded is not None and [Path(item).resolve() for item in getattr(loaded, "__path__", ())] != [package]:
        raise ValueError(f"--python-dir: a package named {AGENT_PACKAGE} is already loaded from elsewhere")
    if loaded is None:
        spec = importlib.util.spec_from_file_location(AGENT_PACKAGE, init, submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[AGENT_PACKAGE] = module
        spec.loader.exec_module(module)
    if _AgentFinder not in sys.meta_path:
        sys.meta_path.insert(0, _AgentFinder)
    _agent_package_dir = package
    return package


class _AgentLoader(importlib.abc.Loader):
    """Runs an agent module from its file's bytes, read once and kept on the module (never a cached .pyc)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: Any) -> None:
        source = self.path.read_bytes()
        module.__photontest_agent_source__ = source
        exec(compile(source, str(self.path), "exec"), module.__dict__)


class _AgentFinder:
    """Every import of ``agent_columns.<name>`` (``import`` inside an agent module too) loads the trusted file
    (``agent_module_file``) with ``_AgentLoader``; any other ``agent_columns.<name>`` is not found."""

    @staticmethod
    def find_spec(name: str, path: Any = None, target: Any = None) -> Any:
        if _agent_package_dir is None or not name.startswith(AGENT_PACKAGE + "."):
            return None
        file = agent_module_file(name)
        if file is None:
            raise ModuleNotFoundError(f"No agent column module {name} (a plain file {AGENT_PACKAGE}/<name>.py in the "
                                      "--python-dir folder)", name=name)
        return importlib.util.spec_from_file_location(name, file, loader=_AgentLoader(file))


def forget_agent_modules() -> None:
    """Drop every loaded agent module, so the next import runs each one from its current file (a module that imports
    another one included)."""
    package = sys.modules.get(AGENT_PACKAGE)
    for name in [name for name in list(sys.modules) if name.startswith(AGENT_PACKAGE + ".")]:
        sys.modules.pop(name, None)
        if package is not None:
            vars(package).pop(name.partition(".")[2], None)


def agent_sources() -> dict[str, bytes]:
    """The source of each loaded agent module: the exact bytes its loader ran."""
    return {name: module.__photontest_agent_source__ for name, module in sorted(list(sys.modules.items()))
            if name.startswith(AGENT_PACKAGE + ".") and hasattr(module, "__photontest_agent_source__")}


def agent_module_file(module: str) -> Path | None:
    """The file of agent module ``agent_columns.<name>`` when this process trusts the folder and the file is a plain
    file (not a link) directly inside it; else None. Never imports."""
    package, _, name = str(module or "").partition(".")
    if _agent_package_dir is None or package != AGENT_PACKAGE or not AGENT_MODULE_NAME.fullmatch(name) \
            or keyword.iskeyword(name):
        return None
    path = _agent_package_dir / f"{name}.py"
    if path.is_symlink() or not path.is_file() or path.resolve().parent != _agent_package_dir:
        return None
    return path


def _import(module_name: str) -> Any:
    """Import a trusted module. An agent module is loaded from its own file's current bytes (again whenever they
    change, so a rewrite takes effect at once and the old code never runs after it)."""
    path = agent_module_file(module_name)
    module = sys.modules.get(module_name)
    if path is not None and module is not None and \
            getattr(module, "__photontest_agent_source__", None) != path.read_bytes():
        sys.modules.pop(module_name, None)  # its file changed: load it again (_AgentFinder)
    return importlib.import_module(module_name)


def _resolve(where: str, target: str) -> tuple[Callable[..., Any], ColumnInfo]:
    module_name, _, attr = target.partition(":")
    if not column_trust(target):
        if module_name.partition(".")[0] == AGENT_PACKAGE:
            raise FeatureProviderError(
                f"{where}: '{module_name}' is an agent-written module. It is trusted only in the MCP server started "
                f"with --python-dir PATH, as the file PATH/{AGENT_PACKAGE}/<name>.py (not a link)")
        raise FeatureProviderError(
            f"{where}: module '{module_name}' is not trusted. Install it with a '{COLUMN_ENTRY_POINT_GROUP}' entry "
            f"point, or list it in {TRUSTED_COLUMN_MODULES_ENV}")
    try:
        module = _import(module_name)
    except Exception as exc:
        raise FeatureProviderError(f"{where}: cannot import '{module_name}': {type(exc).__name__}: {exc}") from exc
    fn = getattr(module, attr, None)
    if fn is None:
        raise FeatureProviderError(f"{where}: module '{module_name}' has no function '{attr}'")
    if is_book(fn):  # the name of a t.book(...) is its column
        from photontest.tree._spec import column_from_spec

        fn = column_from_spec(fn)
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
        taken = [name for name, item in list(signature.parameters.items())[1:]
                 if item.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]
        wrong = sorted(set(params) - set(taken))
        if not wrong:
            raise FeatureProviderError(f"{where}: {target}: {exc}") from None
        near = [name for item in wrong for name in difflib.get_close_matches(item, taken)]
        names = list(dict.fromkeys([*near, *taken]))
        listed = ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")
        raise FeatureProviderError(
            f"{where}: {target} does not take {', '.join(wrong)}; it takes {listed or 'no parameters'}") from None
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
    tree = getattr(fn, "__photontest_tree__", None)
    if tree is not None:  # a weight that is the tree's own is left out: a live log from before it was a parameter fits
        from photontest.tree._book import own_weights

        own = {**own_weights(tree), "weight": 1}
        resolved = {name: value for name, value in resolved.items()
                    if name not in own or isinstance(value, bool) or value != own[name]}
    return resolved


def _pass_identity(fn: Callable[..., Any], info: ColumnInfo, target: str, resolved: Mapping[str, Any],
                   warmups: Mapping[str, int]) -> bytes:
    """What a remembered look-ahead pass is keyed on, besides the data: the settings, the parameters the function
    gets (defaults filled in), and its code and the bytes of its source file (or the function's declared
    ``identity``), and for an agent column (``agent_columns``) every module file of the agent folder. Empty, so
    never remembered, when the function has no source file or these cannot be recorded."""
    try:
        settings = json.dumps({"target": target, "params": dict(resolved), "warmup": dict(warmups),
                               "inputs": list(info.inputs), "full_history": list(info.full_history)},
                              sort_keys=True)
        if info.identity is not None:
            own = info.identity()
            if not own:
                return b""
            parts = [settings.encode(), own]
        else:
            path = inspect.getsourcefile(fn)
            if not path:
                return b""
            with open(path, "rb") as handle:
                parts = [settings.encode(), marshal.dumps(fn.__code__), handle.read()]
        if target.startswith(AGENT_PACKAGE + ".") and _agent_package_dir is not None:
            parts.append(_agent_folder_digest())  # an agent module may import any other one
        return b"\0".join(parts)
    except (AttributeError, OSError, TypeError, ValueError):
        return b""


def _agent_folder_digest() -> bytes:
    """One sha256 over every module file in the agent folder (sorted names and bytes): an edit of any of them, by
    hand too, changes the remembered-pass key of every agent column."""
    digest = hashlib.sha256()
    for path in sorted(_agent_package_dir.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.digest()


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
    causal_check = cfg.get("causal_check")
    problems = (_spec_problems(alias, target, out, params, causal_check, cfg.get("tree"))
                or column_alias_problems(alias))
    if problems:
        raise FeatureProviderError("; ".join(problems))
    fn, info, target = resolve_column_spec(where, cfg)
    if out is None:
        if len(info.outputs) != 1:
            raise FeatureProviderError(f"{where}: {target} declares {len(info.outputs)} outputs "
                                       f"({', '.join(info.outputs)}); choose one with out = \"...\"")
        out = info.outputs[0]
    elif out not in info.outputs:
        raise FeatureProviderError(f"{where}: {target} has no output '{out}'; it declares {', '.join(info.outputs)}")
    resolved = _resolved_params(fn, params, where, target)
    warmup = info.warmup
    if callable(warmup):
        try:
            warmup = warmup(**_named(warmup, resolved))
        except Exception as exc:
            raise FeatureProviderError(f"{where}: the warmup function of {target} failed: "
                                       f"{type(exc).__name__}: {exc}") from exc
    problem = _warmup_problem(warmup, info.outputs)
    if problem:
        raise FeatureProviderError(f"{where}: {target}: {problem}")
    warmups = ({name: int(warmup[name]) for name in info.outputs} if isinstance(warmup, Mapping)
               else dict.fromkeys(info.outputs, int(warmup)))
    compute = _column_compute(alias, target, fn, out, info, params, resolved, warmups, causal_check,
                              _pass_identity(fn, info, target, resolved, warmups))
    tree = getattr(fn, "__photontest_tree__", None)
    one_event = tree is not None and len(tree.events) == 1
    return FeatureProviderDefinition(
        name=alias, outputs=(alias,), compute=compute, history_bars_required=0,
        live_support="backtest_only" if one_event else "supported",
        live_reason=("a weights book that trades at the next open alone (slot next_open, or decision times) runs in "
                     "backtests only; live and paper take the slots close_to_close, overnight and day") if one_event else "")


def _plain(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def describe_column(target: str) -> dict[str, Any]:
    """What a trusted column function offers: outputs, parameters with defaults, warm-ups at the defaults, inputs,
    full-history outputs and, for a weights tree, its nodes and slots."""
    fn, info = _resolve(f"Column {target!r}", target)
    signature = list(inspect.signature(fn).parameters.values())[1:]
    params = {item.name: item.default for item in signature if item.default is not inspect.Parameter.empty
              and item.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
    required = [item.name for item in signature if item.default is inspect.Parameter.empty
                and item.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    warmup = info.warmup
    if callable(warmup):
        try:
            warmup = warmup(**_named(warmup, params))
        except Exception as exc:  # the defaults may not be enough; say so instead of failing the listing
            warmup = f"needs parameters ({type(exc).__name__}: {exc})"
    item: dict[str, Any] = {"target": target, "doc": (inspect.getdoc(fn) or "").split("\n")[0],
                            "outputs": list(info.outputs), "parameters": {k: _plain(v) for k, v in params.items()},
                            "required": required,
                            "warmup": dict(warmup) if isinstance(warmup, Mapping) else warmup,
                            "inputs": list(info.inputs), "full_history": list(info.full_history)}
    tree = getattr(fn, "__photontest_tree__", None)
    if tree is not None:
        from photontest.tree import describe

        item["tree"] = describe(tree)
    return item


def _is_column(obj: Any) -> bool:
    """Whether a module's object is a column: a marked function or a ``t.book(...)``."""
    return isinstance(getattr(obj, "__photontest_column__", None), ColumnInfo) or is_book(obj)


def installed_columns() -> list[dict[str, Any]]:
    """Every trusted column function: the functions offered in the ``photontest.columns`` entry-point group, the
    marked functions of the modules in ``PHOTONTEST_TRUSTED_COLUMN_MODULES`` and of the agent modules
    (``agent_columns``). One that cannot load is listed with its error."""
    targets: list[str] = []
    modules = [str(getattr(entry, "value", "") or "").strip() for entry in _column_entry_points()]
    modules += [item.strip() for item in os.environ.get(TRUSTED_COLUMN_MODULES_ENV, "").split(",") if item.strip()]
    found: list[dict[str, Any]] = []
    for value in modules:
        if ":" in value:
            targets.append(value)
            continue
        try:
            module = importlib.import_module(value)
        except Exception as exc:
            found.append({"target": value, "error": f"cannot import: {type(exc).__name__}: {exc}"})
            continue
        targets += [f"{value}:{name}" for name, obj in sorted(vars(module).items()) if _is_column(obj)]
    for target in dict.fromkeys(targets):
        try:
            found.append(describe_column(target))
        except Exception as exc:
            found.append({"target": target, "error": str(exc)})
    return found + agent_columns()


def agent_columns(name: str | None = None) -> list[dict[str, Any]]:
    """The marked functions of the agent modules (``--python-dir``), or of the one module ``name``, described like
    ``installed_columns`` and marked ``"agent": true``. A module that cannot load is listed with its error. Empty
    when this process trusts no agent folder."""
    if _agent_package_dir is None:
        return []
    names = [name] if name else sorted(path.stem for path in _agent_package_dir.glob("*.py"))
    found: list[dict[str, Any]] = []
    for module_name in (f"{AGENT_PACKAGE}.{item}" for item in names):
        if agent_module_file(module_name) is None:
            continue
        try:
            module = _import(module_name)
        except Exception as exc:
            found.append({"target": module_name, "agent": True, "error": f"cannot import: {type(exc).__name__}: {exc}"})
            continue
        for attr, obj in sorted(vars(module).items()):
            if _is_column(obj):
                try:
                    found.append({**describe_column(f"{module_name}:{attr}"), "agent": True})
                except Exception as exc:
                    found.append({"target": f"{module_name}:{attr}", "agent": True, "error": str(exc)})
    return found


def full_history_notes(specs: Any) -> list[dict[str, Any]]:
    """One info line naming the script column outputs whose short-history check is skipped (declared
    ``full_history``), or none. Resolves the trusted targets the run has already loaded; skips any it cannot."""
    named: list[str] = []
    for spec in specs:
        config = dict(getattr(spec, "config", None) or {})
        if getattr(spec, "builder_path", None) != SCRIPT_COLUMN_BUILDER or config.get("causal_check") != "on":
            continue
        try:
            _fn, info, _label = resolve_column_spec("", config)
        except FeatureProviderError:
            continue
        out = config.get("out") or (info.outputs[0] if len(info.outputs) == 1 else None)
        if out in info.full_history:
            named.append(f"'{config.get('alias')}'")
    if not named:
        return []
    return [{"stage": "info", "handler": "full_history", "exception_type": "Info", "fallback_action": "not_checked",
             "message": ("the short-history look-ahead check is skipped for script columns " + ", ".join(named)
                         + " (they read history from the start on purpose: full_history)")}]


class _Bars:
    """Read-only bars for a column function: ``O``, ``H``, ``L``, ``C``, ``V`` DataFrames (dates x symbols), lazy;
    ``bars["Name"]`` reads a declared input (or a price field) the same way; ``bars.has("Name")`` says whether the
    data loads it (never a read); ``bars.tf(size, fn)`` reads coarser finished bars."""

    __slots__ = ("_load", "_inputs", "_has", "_clock", "_daily", "_coarse")

    def __init__(self, load: Callable[[str], Any], inputs: tuple[str, ...] = (),
                 has: Callable[[str], bool] | None = None, clock: Callable[[], Any] | None = None,
                 daily: Callable[[], Mapping[str, Any] | None] | None = None) -> None:
        object.__setattr__(self, "_load", load)
        object.__setattr__(self, "_inputs", tuple(inputs))
        object.__setattr__(self, "_has", has)
        object.__setattr__(self, "_clock", clock)
        object.__setattr__(self, "_daily", daily)
        object.__setattr__(self, "_coarse", {})

    def has(self, name: str) -> bool:
        """Whether ``bars[name]`` is a price field or a declared input the data loads."""
        return name in _BAR_KEYS or (name in self._inputs and (self._has is None or bool(self._has(name))))

    def clock(self) -> Any:
        """The run's bars on its exchange calendar (``photontest.bar_clock.BarClock``)."""
        if self._clock is None:
            raise ValueError("coarser bars and decision times need the bars of a run")
        return self._clock()

    def tf(self, size: str, fn: Callable[..., Any], /, **params: Any) -> Any:
        """``fn(bars, **params)`` on the finished ``size`` bars, shown on the run's rows: each row has the value of the
        last ``size`` bar that was finished when the row's own bar ended (missing before the first one).

        ``size``: ``"5m"``, ``"1h"``, ... or ``"1d"``. ``fn`` gets bars like these with one row per ``size`` bar
        (``tf`` included, for a rule on 5-minute bars that reads yesterday's close) and returns a table on them, as a
        leaf does. The bars count from the session's open, the last one ends at the close
        and an unfinished one is never shown. ``"1d"`` reads the run's daily input (``tf_data: {"1d": ...}``) when it
        has one, else days built from the run's bars. Needs bars finer than a day and the run options ``calendar`` and
        ``bar_label``."""
        import pandas as pd

        from photontest.engine.strategy_clock import _normalize_timeframe_code

        size, rows = _normalize_timeframe_code(size, field_name="bars.tf: the size"), self.C
        if size not in self._coarse:
            clock = self.clock()
            read, last = clock.coarse(size, self._load, self._daily and size == "1d" and self._daily())
            read = lru_cache(maxsize=None)(read)
            self._coarse[size] = _Bars(read, self._inputs, self._has, lru_cache(maxsize=1)(
                lambda: clock.coarser(read("C").index, size)), self._daily), last
        coarse, last = self._coarse[size]
        name = f"bars.tf({size!r}, {getattr(fn, '__name__', 'fn')})"
        shown = np.full(rows.shape, np.nan)
        known = last >= 0
        if known.any():  # else no such bar is finished yet: nothing to run ``fn`` on
            values = _aligned(name, "its function", fn(coarse, **params), coarse.C.index, list(rows.columns))
            shown[known] = values[last[known]]
        return pd.DataFrame(shown, index=rows.index, columns=rows.columns, copy=False)

    def _preload(self, names: tuple[str, ...]) -> None:
        """Load these price fields and declared inputs now, each one the data has (never probed; one that does not
        load stays for its reader to raise): a forked fold worker then reads loaded frames only
        (``photontest.tree._pool``)."""
        for name in names:
            if (name in _BAR_KEYS or name in self._inputs) and (self._has is None or self._has(name)):
                try:
                    self._load(name)
                except Exception:  # whatever it is, its reader raises it (a serial fold holds only that node)
                    pass

    def __getitem__(self, name: str) -> Any:
        if name not in _BAR_KEYS and name not in self._inputs:
            raise FeatureProviderError(f"bars[{name!r}] is not a declared input; add it to @pt.column(inputs=...)")
        return self._load(name)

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
        if key not in _BAR_KEYS:
            raise FeatureProviderError(f"{where}: the data has no column {key!r} (a declared input)") from None
        raise FeatureProviderError(f"{where}: the bars have no {key} prices") from None
    values = np.asarray(raw)[:stop, seen].astype(np.float64)
    if key == "V" and not np.any(values[np.isfinite(values)] > 0):
        raise _no_volume(where)
    values.flags.writeable = False
    return pd.DataFrame(values, index=index, columns=symbols, copy=False)


def _supplied_days(where: str, options: Mapping[str, Any], symbols: list[str]) -> dict[str, Any] | None:
    """The fields of the run's daily input (``tf_data: {"1d": frame}``) as dates x symbols tables, or None without one."""
    import pandas as pd

    from photontest.engine.run import _normalize_df_for_cache

    given = (options.get("tf_data") or {}).get("1d")
    if given is None:
        return None
    if not isinstance(given, pd.DataFrame):
        raise FeatureProviderError(f"{where}: bars.tf(\"1d\", ...) reads tf_data 1d as a loaded (date, symbol) table, "
                                   f"not {type(given).__name__}")
    given = _normalize_df_for_cache(given)
    fields = {}
    for name in _BAR_KEYS:
        if name in given.columns:
            table = given[name].unstack().reindex(columns=symbols).astype(np.float64)
            table.index = pd.DatetimeIndex(table.index).tz_localize(None).normalize()
            fields[name] = table
    return fields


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


def _function_key(fn: Callable[..., Any]) -> tuple[Any, int]:
    """What makes two resolved column functions the same: the function, and for a bound method also its instance
    (``obj.f`` read twice gives two equal but distinct bound methods)."""
    return getattr(fn, "__func__", fn), id(getattr(fn, "__self__", None))


def _checks_on(causal_check: str | None, *, live: bool) -> bool:
    """Whether a Column item's look-ahead check runs: opt-in in backtests (``"on"`` only), on by default in live and
    paper (anything except explicit ``"off"``). A backtest of a book that reads an ``at: open`` series runs the
    open-time test alone by default (``compute``)."""
    return causal_check != "off" if live else causal_check == "on"


def _evaluation_items(shared: Any, fn: Callable[..., Any], info: ColumnInfo,
                      resolved: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    """``(out, causal_check)`` of each of the run's Column items that shares this evaluation: the same function with
    the same resolved parameters."""
    found = []
    mine = json.dumps(dict(resolved), sort_keys=True, default=repr)
    for spec in (shared or {}).get("provider_specs", ()) if isinstance(shared, dict) else ():
        config = dict(getattr(spec, "config", None) or {})
        if not is_script_column_spec(spec):
            continue
        try:
            other_fn, _other_info, target = resolve_column_spec("", config)
            other = _resolved_params(other_fn, dict(config.get("params") or {}), "", target)
        except FeatureProviderError:
            continue
        if _function_key(other_fn) == _function_key(fn) and json.dumps(other, sort_keys=True, default=repr) == mine:
            found.append((config.get("out") or info.outputs[0], config.get("causal_check")))
    return found


def _read_outputs(shared: Any, fn: Callable[..., Any], info: ColumnInfo, out: str,
                  resolved: Mapping[str, Any], *, live: bool = False) -> list[str]:
    """The outputs the look-ahead check compares, in order: every output of a weights tree, each part before what is
    built on it (a leak shows first in its own node's outputs), else the outputs the run's checked Column items read
    from this same function with the same resolved parameters (the grouping of the shared evaluation), ``out``
    included."""
    if getattr(fn, "__photontest_tree__", None) is not None:
        from photontest.tree._book import compare_order

        return compare_order(fn.__photontest_tree__)
    reads = {out} | {name for name, check in _evaluation_items(shared, fn, info, resolved)
                     if _checks_on(check, live=live)}
    return [name for name in info.outputs if name in reads]


def _kept_outputs(shared: Any, fn: Callable[..., Any], info: ColumnInfo, out: str,
                  resolved: Mapping[str, Any]) -> tuple[str, ...]:
    """The outputs a weights book's fold keeps when no full look-ahead check runs on it: the book's own and every output
    a Column item sharing this evaluation reads (trackers and unchecked items too). The others are dropped once their
    parent has combined them. The full check's fold keeps them all: it compares every node's outputs, so a leak
    names its node."""
    from photontest.tree._book import event_outputs

    reads = {*event_outputs("book", fn.__photontest_tree__.events), out} | {name for name, _check in _evaluation_items(shared, fn, info, resolved)}
    return tuple(name for name in info.outputs if name in reads)


def is_weights_column(config: Mapping[str, Any]) -> bool:
    """Whether a script column spec's config is a weights book's (False when it does not resolve)."""
    if config.get("tree") is not None:
        return True
    try:
        fn, _info, _target = resolve_column_spec("", config)
    except FeatureProviderError:
        return False
    return getattr(fn, "__photontest_tree__", None) is not None


def weights_column_key(config: Mapping[str, Any]) -> str | None:
    """The live weights log key of a script column spec's config (its label and resolved parameters, as ``compute``
    keys its blocks), or None when it is not a weights tree."""
    fn, _info, target = resolve_column_spec("", config)
    if getattr(fn, "__photontest_tree__", None) is None:
        return None
    resolved = _resolved_params(fn, dict(config.get("params") or {}), "", target)
    return f"{target}|{json.dumps(dict(resolved), sort_keys=True, default=repr)}"


def _check_causal(alias: str, run: Callable[..., Any], inputs: Mapping[str, Any], full: Mapping[str, np.ndarray],
                  warmups: Mapping[str, int], key: str, full_history: tuple[str, ...],
                  open_inputs: tuple[str, ...] = (), **tests: Any) -> None:
    """Hand-off to the look-ahead checks, looked up at call time."""
    from photontest import causal_check

    causal_check.check_column(alias, run, inputs, full, warmups, key, full_history=full_history,
                              open_inputs=open_inputs, **tests)


def _script_leak(exc: BaseException, fn: Callable[..., Any]) -> None:
    """Put in front of a weights book's look-ahead failure (in place) which part fails: a script part, a node or an
    event overlay. The check compares the parts before what is built on them
    (``photontest.tree._book.compare_order``), so the output that failed belongs to the first one."""
    from photontest.tree._book import Part, Script, _label, _walk, event_outputs, weighted_sum

    output = (getattr(exc, "cell", None) or {}).get("output")
    tree = getattr(fn, "__photontest_tree__", None)
    if tree is None or not output:
        return
    item = next((item for item in _walk(tree.nodes) if output in event_outputs(item.name)), None)
    if item is None:  # the book's own output
        more = "Every node passes the look-ahead check; an event overlay fails it"
        parts = [_label(part) for part in tree.event_overlays]
    elif isinstance(item, Script):
        more = (f"The script {Path(item.path).name} reads data after the date it decides on; a script part's orders "
                "must use only data up to its decision")
        parts = []
    else:
        more = f"The first part that fails the look-ahead check is node {item.name!r}"
        parts = [f"leaf {_label(child)}" for child in item.children if isinstance(child, Part)]
        parts += [_label(part) for part in (item.combine, *item.overlays) if part.fn is not weighted_sum]
    if parts:
        more += f" ({', '.join(parts)})"
    exc.args = (f"{more}. {exc.args[0] if exc.args else exc}", *exc.args[1:])


def _moved_days(clock: Any, rows: Any, close: Any) -> Any:
    """Per session and symbol, how far a look-ahead rerun moved the session's last close (1: not at all)."""
    inside = clock.window >= 0
    moved = rows[inside] / close.loc[rows.index[inside]]
    return moved.groupby(clock.days[clock.session[clock.window[inside]]]).last()


def _loaded(matrices: Mapping[str, Any], key: str) -> bool:
    """Whether a declared input is loaded, without counting as a read on the Rust glue's guarded view."""
    check = getattr(matrices, "loaded", None)
    return bool(check(key)) if callable(check) else key in matrices


def target_reads(strategies: Any, options: Mapping[str, Any] | None) -> dict[str, set[str]]:
    """Each trading target owner's (``position_mode="target"``, not a tracker) names its target formulas read
    (``target_events`` and ``quantity_expr``), lower-cased, through the run's Library (``options["library"]``) and
    the strategy's vars. Strategies may be given as dictionaries, as the engine accepts them."""
    from photontest.dsl_field_contract import target_event_formulas
    from photontest.engine.run import coerce_strategies
    from photontest.realtest_execution import _expression_identifiers
    from photontest.vars_substitute import apply_strategy_vars

    listed, _ = coerce_strategies(strategies)
    library = {str(key).lower(): str(value) for key, value in dict((options or {}).get("library") or {}).items()}
    found: dict[str, set[str]] = {}
    for strategy in apply_strategy_vars([item for item in listed
                                         if str(getattr(item, "position_mode", "orders")) == "target"
                                         and not getattr(item, "is_tracker", False)]):
        names: set[str] = set()
        todo = [text for _, text in target_event_formulas(strategy)]
        if getattr(strategy, "target_events", None) is None and isinstance(getattr(strategy, "quantity_expr", None), str):
            todo.append(strategy.quantity_expr)
        while todo:
            for identifier in _expression_identifiers(str(todo.pop()))[0]:
                name = str(identifier).strip().lower()
                if name not in names:
                    names.add(name)
                    if name in library:
                        todo.append(library[name])
        found[str(strategy.name)] = names
    return found


def _column_compute(alias: str, target: str, fn: Callable[..., Any], out: str, info: ColumnInfo,
                    params: Mapping[str, Any], resolved: Mapping[str, Any], warmups: Mapping[str, int],
                    causal_check: str | None, identity: bytes) -> Callable[..., Any]:
    """The provider's ``compute(cache, matrices, context)``. It reads only ``cache.all_dates``,
    ``cache.symbols``, ``matrices[k]`` for the price fields and inputs it needs and ``context["options"]``,
    which keeps it valid on the Rust glue's restricted views.

    The function sees the rows up to the test end and only the symbols with a close in them, in the full run and in
    each look-ahead rerun (a symbol listed later is not known yet); the others get missing values.
    One evaluation (and one check) is shared, through ``context["shared"]`` (one run's providers), by every alias of
    the same function with the same resolved parameters; the check compares the outputs the run's checked Column
    items read, each past its own warm-up.
    ``identity`` keys a remembered look-ahead pass (``_pass_identity``); empty means never remembered."""
    where = f"Column '{alias}'"
    single = len(info.outputs) == 1
    is_tree = getattr(fn, "__photontest_tree__", None) is not None

    def evaluate(load: Callable[[str], Any], index: Any, symbols: list[str],
                 has: Callable[[str], bool], settings: Any, clock: Callable[[], Any],
                 daily: Callable[[], Mapping[str, Any] | None]) -> Mapping[str, np.ndarray]:
        from photontest.tree._book import FOLD, Lazy

        token = FOLD.set(settings)
        try:
            result = fn(_Bars(load, info.inputs, has, clock, daily), **params)
        except FeatureProviderError:
            raise
        except Exception as exc:
            raise FeatureProviderError(f"{where} ({target}) failed: {type(exc).__name__}: {exc}") from exc
        finally:
            FOLD.reset(token)
        if isinstance(result, Mapping):
            if out not in result:
                raise FeatureProviderError(f"{where}: {target} returned no output '{out}' (it returned "
                                           f"{', '.join(map(str, result)) or 'nothing'})")
            frames = result
        elif not single:
            raise FeatureProviderError(f"{where}: {target} declares several outputs, so it must return a dict of "
                                       "output name to DataFrame")
        else:
            frames = {out: result}
        # Missing on every row without the symbol's own bar (before its first bar and in a gap: no decision there)
        # and for each output's first `warmup` own bars. A weights book counts rows: its leaves have applied their own
        # warm-ups per symbol, and what comes after them (overlays, the hedge) starts with the book, not with a symbol.
        has_bar = np.isfinite(load("C").to_numpy())
        bars_so_far = np.arange(1, len(has_bar) + 1)[:, None] if is_tree else np.cumsum(has_bar, axis=0)

        def cleaned(name: str, frame: Any = None) -> np.ndarray:
            array = _aligned(where, target, frames[name] if frame is None else frame, index, symbols)
            array[(bars_so_far <= warmups[name]) | ~has_bar] = np.nan
            return array

        live = settings.live
        if live is not None and live.continuing is not None:  # the continuing book, by the book's own rule
            live.continuing = cleaned("book_open", live.continuing)
        names = [name for name in info.outputs if name in frames]
        return Lazy(names, cleaned) if is_tree else {name: cleaned(name) for name in names}  # a tree's fit the bars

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
        shared = (context or {}).get("shared")
        made = (shared or {}).get("provider_outputs", ()) if isinstance(shared, dict) else ()
        for name in info.inputs:
            if name in made:
                raise FeatureProviderError(f"{where}: input {name!r} is made by a feature provider in this run; "
                                           "inputs must be columns of the loaded data")
        from photontest.causal_check import TESTS
        from photontest.engine.rust.spec import _intraday_sessions
        from photontest.series import align, compose, read_series, series_specs
        from photontest.tree import _live
        from photontest.tree._book import FoldSettings, Lazy
        from photontest.tree._times import Plan

        try:
            configured = series_specs(options)
        except ValueError as exc:
            raise FeatureProviderError(f"{where}: {exc}") from None
        series_names = [name for name in info.inputs if name in configured]
        for name in series_names:
            if _loaded(matrices, name):
                raise FeatureProviderError(f"{where}: input {name!r} is both a data column and a series; rename one")
            if configured[name]["at"] == "open" and not is_tree:
                raise FeatureProviderError(
                    f"{where}: series {name!r} is known before the open (at: open), so only a weights book's open "
                    "targets may read it; a column's values count as known at the close")
        memo = (_function_key(fn), json.dumps(dict(resolved), sort_keys=True, default=repr), stop)
        entry = shared.get(memo) if isinstance(shared, dict) else None
        # A live step of a weights book (the live cycle sets ``weights_log``, maybe empty; absent in backtests and
        # activation) follows the live rules (``photontest.tree._live``). Its look-ahead check is their quick cut test
        # and the daily full check's failure (run option ``_weights_check``, {column key: why}, never logged); the
        # daily check itself (``_weights_full_check``, ``photontest_live.weights_check``) runs the full check on the
        # live inputs and raises a failure.
        logged = options.get("weights_log") if is_tree else None

        def clock_of(rows: Any) -> Callable[[], Any]:
            """The clock of these rows, made when a function asks for coarser bars or decision times."""
            from photontest.bar_clock import BarClock

            return lru_cache(maxsize=1)(lambda: BarClock.of(rows, options))

        full_check = logged is not None and bool(options.get("_weights_full_check"))
        live = ((context or {}).get("engine_mode") == "live"
                or bool(options.get("_live_step"))
                or full_check)
        column_key = f"{target}|{memo[1]}"
        blocks = [block for block in logged or () if block.get("key") == column_key]
        if entry is None:
            inputs: dict[str, Any] = {}
            # Each series input: its own rows before the first bar here, its one value per bar row in ``inputs`` (a
            # one-column frame, cut and changed with the bars by the look-ahead checks). A live weights step that
            # cannot read a series leaves it not loaded: the nodes reading it hold. Another live step (a plain
            # column) reads it as having no values: its readers see missing values, series_value_stale says why.
            series_rows: dict[str, Any] = {}
            series_read: dict[str, Any] = {}  # the file's rows, for the short-history test
            capture = orders_mode._ACTIVE.get()
            if series_names and index.normalize().has_duplicates:
                # A value dated d is known at d's close (or before its open), not on d's intraday bars.
                raise FeatureProviderError(f"{where}: series inputs ({', '.join(series_names)}) need daily bars; "
                                           "these bars have several rows per day")
            for name in series_names:
                event_facts = (options.get("series_seen") or {}).get(name)
                # a replay of an event that could not read the file reads it as that event did: unreadable
                unreadable = event_facts.get("error") if isinstance(event_facts, Mapping) and logged is None else None
                try:
                    if unreadable is not None:
                        raise ValueError(unreadable)
                    read = read_series(name, configured[name])
                except ValueError as exc:
                    if logged is not None:
                        continue
                    if options.get("series_asof") is None:
                        raise FeatureProviderError(f"{where}: {exc}") from None
                    unreadable = str(exc)[:300]
                    read = read_series(name, {"values": pd.Series([], index=pd.DatetimeIndex([]), dtype=float)})
                pre, bar, facts = align(read, configured[name], dates, stop, options.get("series_asof"),
                                        event_facts, options.get("calendar"))
                if unreadable is not None and facts is not None:
                    facts = {**facts, "error": unreadable}
                series_rows[name], series_read[name] = pre, read
                inputs[name] = pd.DataFrame(bar, index=index, columns=[name])
                # an open-time series is the next open's input: a close step does not report it
                if facts is not None and capture is not None and not (
                        configured[name]["at"] == "open" and options.get("close_decision_bar") is not None):
                    capture.series[name] = facts

            def load(key: str) -> Any:
                if key in series_rows:
                    return compose(key, series_rows[key], inputs[key].to_numpy(), index)
                if key not in inputs:
                    inputs[key] = _bar_frame(where, key, matrices, stop, seen, index, names)
                return inputs[key]

            entry = {"load": load, "inputs": inputs, "checked": (), "failure": None, "hold": None,
                     "series": series_rows, "series_read": series_read,
                     "has": lambda key: key in series_rows or _loaded(matrices, key),
                     "clock": clock_of(index),
                     "daily": lru_cache(maxsize=1)(lambda: _supplied_days(where, options, names))}
            if logged is not None:
                entry["hold"] = _live.Hold(held=_live.newest_rows(blocks), has=entry["has"])
            compared = (logged is None or full_check) and any(_checks_on(check, live=live) for check in (
                causal_check, *(item for _name, item in _evaluation_items(shared, fn, info, resolved))))
            entry["outputs"] = _kept_outputs(shared, fn, info, out, resolved) if is_tree else info.outputs
            entry["settings"] = FoldSettings(live=entry["hold"], workers=int(options.get("fold_workers") or 1),
                                             keep=None if compared or not is_tree else frozenset(entry["outputs"]),
                                             calendar=options.get("calendar") or None,
                                             sessions=lambda rows: _intraday_sessions(options, rows, None))
            try:
                entry["full"] = evaluate(load, index, names, entry["has"], entry["settings"], entry["clock"],
                                         entry["daily"])
            except Exception as exc:
                if logged is None:
                    raise
                entry["full"], entry["failure"] = None, str(exc)[:300]  # recoverable in live (weights_fold_failed)
            if isinstance(shared, dict):
                shared[memo] = entry
        full = entry["full"]
        if full is not None and out not in full:
            raise FeatureProviderError(f"{where}: {target} returned no output '{out}' (it returned "
                                       f"{', '.join(full) or 'nothing'})")
        if full_check and full is None:
            raise FeatureProviderError(f"{where}: the fold failed, so it was not checked: {entry['failure']}")
        open_series = tuple(name for name in entry["series"] if configured[name]["at"] == "open")
        tests = (TESTS if _checks_on(causal_check, live=live) else
                 ("open_time",) if causal_check is None and open_series else ())
        if set(tests) - set(entry["checked"]) and full is not None and (logged is None or full_check):
            hold, series_rows = entry["hold"], entry["series"]
            for key in ("O", "H", "L", "C") + tuple(key for key in info.inputs if entry["has"](key)):
                entry["load"](key)  # a missing input is not loaded: a held node's, or a script part's optional one
            checked = {key: entry["inputs"][key] for key in (*_BAR_KEYS, *info.inputs) if key in entry["inputs"]}

            def run(subset: Mapping[str, Any]) -> Mapping[str, np.ndarray]:
                rows = subset["C"]
                shown = np.isfinite(rows.to_numpy(dtype=np.float64)).any(axis=0)

                def load_subset(key: str) -> Any:
                    if key not in subset:
                        raise _no_volume(where) if key == "V" else FeatureProviderError(f"{where}: no {key} bars")
                    if key in series_rows:
                        # A series keeps its whole history before the first bar shown: the short-history test
                        # shortens the bars only, as live loads only recent bars but reads the whole series file
                        # (its own rows before that bar, as live sees them).
                        pre, start = series_rows[key], (index.get_loc(rows.index[0]) if len(rows.index) else 0)
                        if start:
                            pre = align(entry["series_read"][key], configured[key], index[start:], 1,
                                        options.get("series_asof"), None, options.get("calendar"))[0]
                        return compose(key, pre, subset[key].to_numpy(), pd.DatetimeIndex(rows.index))
                    return subset[key].loc[:, shown]

                # the nodes the full run held, held again without running; a new failure stays a check failure
                clock = clock_of(pd.DatetimeIndex(rows.index))

                def daily() -> Any:
                    """The supplied days, each moved as its own bars were: a rule that reads a day early shows."""
                    given = entry["daily"]()
                    moved = None if given is None else _moved_days(clock(), rows, checked["C"])
                    return given and {key: (table * moved.reindex(table.index).fillna(1.0)).loc[:, shown]
                                      for key, table in given.items()}

                got = evaluate(load_subset, pd.DatetimeIndex(rows.index), [str(label) for label in rows.columns[shown]],
                               subset.__contains__,
                               replace(entry["settings"], rerun=True, live=None if hold is None else hold.again()),
                               clock, daily)

                def widened(name: str) -> np.ndarray:
                    values = np.full(rows.shape, np.nan, dtype=np.float64)
                    values[:, shown] = got[name]
                    return values

                return Lazy(got, widened)

            reads = [name for name in _read_outputs(shared, fn, info, out, resolved, live=live) if name in full]
            # no remembered pass while a node is held (its held row is not in the key)
            own_rows = b"".join(f"{name}|{configured[name]['at']}|".encode() + pre.index.asi8.tobytes()
                                + pre.to_numpy(dtype=float).tobytes() for name, pre in series_rows.items())
            # what else a function may read, whether it did or not: a leaf worker's reads are not seen here
            own_rows += repr([options.get(name) for name in ("timeframe", "calendar", "bar_label", "timezone")]).encode()
            days = entry["daily"]() if isinstance((options.get("tf_data") or {}).get("1d"), pd.DataFrame) else None
            own_rows += b"".join(table.index.asi8.tobytes() + table.to_numpy().tobytes() for table in (days or {}).values())
            key = (_check_key(identity + "\0".join(reads).encode() + own_rows, checked, index, names)
                   if identity and not (hold and hold.failed) else "")
            times = fn.__photontest_tree__.times if is_tree else ()
            at = {"decisions": Plan(times, entry["clock"](), entry["load"]("C")).testable()} if times else {}
            try:
                _check_causal(alias, run, checked, Lazy(reads, full.__getitem__),
                              {name: warmups[name] for name in reads}, key,
                              tuple(name for name in info.full_history if name in reads),
                              open_series, tests=tests, **at)
            except Exception as exc:
                _script_leak(exc, fn)
                raise
            entry["checked"] = tests
        if logged is not None:
            if "given" not in entry:
                event = "close" if options.get("close_decision_bar") is not None else "open"
                entry["given"], entry["block"] = _live.step_outputs(
                    alias, column_key, event, entry, blocks, index, names, entry["outputs"],
                    (options.get("_weights_check") or {}).get(column_key), check=not full_check)
            _live.export_block(entry["block"], alias, blocks, index)
            full = entry["given"]
        values = np.full(close.shape, np.nan, dtype=np.float64)
        values[:stop, seen] = full[out]
        return {alias: values}

    return compute


__all__ = [
    "AGENT_PACKAGE",
    "COLUMN_ENTRY_POINT_GROUP",
    "Column",
    "ColumnInfo",
    "RESERVED_COLUMN_KEYWORDS",
    "SCRIPT_COLUMN_BUILDER",
    "TRUSTED_COLUMN_MODULES_ENV",
    "agent_columns",
    "agent_module_file",
    "agent_sources",
    "column",
    "column_alias_problems",
    "column_trust",
    "describe_column",
    "forget_agent_modules",
    "full_history_notes",
    "installed_columns",
    "is_script_column_spec",
    "parse_column_item",
    "script_column_aliases",
    "script_column_provider",
    "trust_agent_folder",
]
