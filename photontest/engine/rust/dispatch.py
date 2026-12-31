"""Choose the core for one backtest and record the choice on the results."""
from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any

from photontest import doctor
from photontest.engine import orders_mode, session
from photontest.engine.step_inputs import STEP_INPUT_OPTIONS

ORDERS_STEP_INPUTS = ("account_value", "close_decision_bar", "close_settlements", "fill_corrections",
                      "missed_open_rows", "seed", "stale_symbols")
_CLOSE_INPUTS = ("close_decision_bar", "close_settlements")


#: A strategy with Python code of its own: that is what the person wrote, so no line calls it slower.
PYTHON_STRATEGY = "Python strategy: runs on the Python engine"


class RustUnsupported(Exception):
    """The Rust core cannot run this backtest exactly; the Python engine runs it instead."""


#: True while live or paper trading asks the core: a step, its replay (``_live_step``) or its Library values (``_item_row``).
_LIVE_RUN: ContextVar[bool] = ContextVar("photontest_live_run", default=False)
#: What ``not_live`` let through in the run at hand, for one line in its notes.
_TESTS_ONLY: ContextVar[dict[str, None] | None] = ContextVar("photontest_tests_only", default=None)


def not_live(what: str) -> None:
    """A shape that tests and order sheets run on Rust and live does not take yet. The line goes when live is shown to give
    the same orders as one long run: an opening, a step, a restart with a shorter history and a deploy with a held position."""
    if _LIVE_RUN.get():
        raise RustUnsupported(f"{what} runs in tests only, not live or on paper yet")
    if (seen := _TESTS_ONLY.get()) is not None:
        seen[what] = None


class RustFallbackRefused(RuntimeError):
    """``core="rust_only"``: the Rust core cannot run this backtest, and falling back to Python is not allowed."""


class WrongCore(RustFallbackRefused):
    """The installed Rust core is not the one this PhotonTest was built with. Never a Python fallback: the core would give
    other results without a word, so the run stops and names the command (``doctor.wrong_core``)."""


class CoreFallbackWarning(UserWarning):
    """``core="rust"``: the Rust core could not run this backtest, so the Python engine ran it."""


_FILL_CAP_KEYS = frozenset({"maxfillexp", "maxfillexposure", "fillshrink"})


def fill_cap_groups(options: Any) -> list[str]:
    """The StatsGroups of ``options`` that use MaxFillExp or FillShrink, the group exposure cap checked at each entry
    fill (a PhotonTest extension the Rust backtest core runs; the Python core, live and paper refuse it)."""
    groups = options.get("stats_groups") if isinstance(options, Mapping) else None
    if isinstance(groups, Mapping):
        rows = [(str(name), group) for name, group in groups.items()]
    elif isinstance(groups, (list, tuple)):
        rows = [(str(group.get("name", group.get("id", i))), group) for i, group in enumerate(groups)
                if isinstance(group, Mapping)]
    else:
        return []
    return [name for name, group in rows if isinstance(group, Mapping) and any(
        str(key).lower().replace("_", "") in _FILL_CAP_KEYS and value is not None for key, value in group.items())]


def _core(options: Any) -> str | None:
    if not isinstance(options, Mapping) or options.get("core") is None:
        return None
    core = str(options.get("core")).strip().lower()
    if core not in {"python", "rust", "rust_only"}:
        raise ValueError(f"options['core'] must be 'python', 'rust' or 'rust_only', got {options.get('core')!r}")
    return core


def requested(options: Any) -> bool:
    """True for ``rust`` (Rust, else Python with a warning) and ``rust_only`` (Rust, else an error)."""
    return _core(options) in {"rust", "rust_only"}


def with_backtest_default(options: Any) -> dict[str, Any]:
    """Backtests default to the Rust core (research entry points since 2026-11-15, ``run_backtest`` since 2026-11-25).

    An explicit ``core`` is kept. Anything the Rust core does not implement falls back to Python for the whole run,
    with a warning and the reason on the result; `core="rust_only"` raises instead.
    """
    merged = dict(options or {})
    if merged.get("core") is None:
        # The private native comparison option (rt_native_compare) runs on the Python engine only.
        merged["core"] = "python" if merged.get("rt_compare_native_lookahead") else "rust"
    return merged


def with_engine_default(options: Any) -> Any:
    """``run_backtest`` without ``core``: the backtest default, next-bar orders included. Step sessions and live steps
    (``_live_step``: a live book names its core itself) keep the Python engine silently, with ``options`` untouched.

    A live deployment without ``portfolio_options.core`` steps on the core this gives a run with no options (Rust;
    owner 2026-12-20: Rust is the default everywhere, live included), so the tests' Python default covers it too."""
    if _core(options) is not None or session._ACTIVE.get() is not None or (options or {}).get("_live_step"):
        return options
    return with_backtest_default(options)


def _refusal(strategies: Any, options: Mapping[str, Any]) -> str | None:
    """Reasons that never reach the lowering: paths that always stay on the Python engine."""
    if session._ACTIVE.get() is not None:
        return "StepSession runs on the Python engine"
    orders = orders_mode._ACTIVE.get() is not None
    for key in STEP_INPUT_OPTIONS:
        if orders and key in ORDERS_STEP_INPUTS and (
                key not in _CLOSE_INPUTS or _close_inputs_supported()):
            continue
        if options.get(key) is not None:
            return f"live step input {key} runs on the Python engine"
    if options.get("strat_data"):
        return "StratData is not in the fast engine yet"
    for strategy in strategies if isinstance(strategies, (list, tuple)) else [strategies]:
        if callable(getattr(strategy, "on_bar", None)) or callable(getattr(strategy, "compile_targets", None)):
            return PYTHON_STRATEGY
    try:
        import photon_rust_core  # noqa: F401
    except ImportError:
        return "the Rust core is not installed (photon_rust_core)"
    # Not in a live step: a book with positions goes on. Its enable was refused on another core, and one session never
    # mixes cores (photontest_live: _enable_blocker, _refuse_mixed_cores).
    if not options.get("_live_step") and (wrong := doctor.wrong_core()):
        raise WrongCore("{}. Run: {}".format(*wrong))
    return None


def _close_inputs_supported() -> bool:
    """The installed core runs the close step inputs (an older build leaves them to Python)."""
    try:
        import photon_rust_core
    except ImportError:
        return False
    return bool(getattr(photon_rust_core, "supports_orders_close_inputs", False))


_warned_reasons: set[str] = set()


_REFUSED_FUNCTION = re.compile(r'(.*: )??(?:op "fn:(\w+)"(?: \(node \d+\))?|'
                               r'node \d+, formula bar .*: Unsupported\("fn:(\w+)"\)( over .*)) is not supported yet')
_REFUSED_NAMES = re.compile(r"lowering: (\{.*\})", re.S)


def _in_words(reason: str, strategies: Any, options: Mapping[str, Any]) -> tuple[str, bool]:
    """A refused function or name as the formula writes it, for ``op "fn:bbmid" (node 13)``, and whether PhotonTest knows it."""
    where = over = ""
    if found := _REFUSED_FUNCTION.fullmatch(reason):
        where, names, over = found[1] or "", [found[2] or found[3]], found[4] or ""
    elif (found := _REFUSED_NAMES.fullmatch(reason)) and all(re.fullmatch(r"name:\w+", key) for key in ast.literal_eval(found[1])):
        names = [key.removeprefix("name:") for key in ast.literal_eval(found[1])]
    elif found and (helper := re.fullmatch(r"\{'helper:(\w+) outside a runtime formula': \d+\}", found[1])):
        word = helper[1].capitalize()
        return (f"{word}(...) works only in exit_rule, exit_stop and exit_limit, beside a word of the position such as BarsHeld: "
                f"{word}(...) and BarsHeld >= 1"), True
    else:
        return reason, True
    from photontest.app_services.domain.indicator_catalog import INDICATOR_CATALOG
    from photontest.engine.input_columns import formula_words, known_word

    spelled = {item.name.casefold(): item.name for item in INDICATOR_CATALOG}
    rows = strategies if isinstance(strategies, (list, tuple)) else [strategies]
    texts = [str(text) for row in rows for text in (row if isinstance(row, dict) else vars(row)).values() if isinstance(text, str)]
    texts += [str(text) for text in (options.get("library") or {}).values()]
    said = []
    for name in names:
        prepared = re.fullmatch(r"_([a-z]+)_\d.*", name)  # a prepared column: _beta_20_d4afb9a2 is Beta(C, O, 20)
        plain = prepared[1] if prepared else name.removeprefix("rt_")
        written = next((match[0] for text in texts if (match := re.search(rf"\b{plain}\b", text, re.I))),
                       spelled.get(plain.casefold(), plain))
        said.append(written)
    said, bare = dict(zip(said, names)), where == over == "" and not _REFUSED_FUNCTION.fullmatch(reason)
    unknown = [word for word, name in said.items() if not known_word(name)]
    if unknown:
        return f"PhotonTest knows no {' and no '.join(map(repr, unknown))}" + (", and the data has no such column" if bare else ""), False
    columns = [word for word, name in said.items() if bare and not known_word(name, formula_words())]  # INSP: only the data can have it
    lacks = [word for word in said if word not in columns]
    parts = [f"{where}{' and '.join(lacks)}{over} {'is' if len(lacks) == 1 else 'are'} not in the fast engine yet"] if lacks else []
    if columns:
        parts.append(f"the data has no column {' and no column '.join(columns)}, and the fast engine knows no such name")
    return "; ".join(parts), True


def python_run_line(reason: str | None, what: str = "run") -> str:
    """What a person reads when the Python engine runs, and why."""
    if reason == PYTHON_STRATEGY:
        return f"{reason}."
    return f"This {what} uses the slower Python engine" + (f": {reason}." if reason else ".")


def slow_sweep_line(results: Any, seconds: float, left: int | None, workers: int = 1) -> str | None:
    """After the first test of a sweep: how long the rest takes when the Python engine runs it, None under a minute or on Rust.
    ``left``: the tests still to run, None when nobody knows their number."""
    first = results[0] if isinstance(results, (list, tuple)) and results else results
    total = seconds if left is None else seconds * left / workers
    if not isinstance(first, Mapping) or not first or first.get("core_path") == "rust" or total < 60:
        return None
    count, unit = (round(total / 3600), "hour") if total >= 5400 else (round(total / 60), "minute")
    reason = (first.get("core_fallback") or {}).get("reason")
    return (f"About {count} {unit}{'' if count == 1 else 's'} for {'each test' if left is None else f'the {left:,} tests left'}: "
            f"this strategy uses the slower Python engine{f', because {reason}' if reason else ''}.")


def fall_back(options: Mapping[str, Any], reason: str, what: str = "run") -> None:
    """A requested Rust run goes to Python: raise for ``rust_only``, else warn and let the caller run Python."""
    if _core(options) == "rust_only":
        raise RustFallbackRefused(f"core='rust_only': the Rust core cannot run this backtest: {reason}")
    # Once per reason per process: Python's own once-per-location memory is reset whenever any code changes the
    # warning filters, which pandas does inside every run, so a 5,000-trial optimization would print 5,000 lines.
    if reason not in _warned_reasons:
        warnings.warn(python_run_line(reason, what), CoreFallbackWarning, stacklevel=3)
        _warned_reasons.add(reason)


def _run_rust(strategies: Any, df_or_cache: Any, initial_capital: float, options: Mapping[str, Any]) -> Any:
    from photontest.engine.rust import spec

    token, seen = _LIVE_RUN.set(bool(options.get("_live_step") or options.get("_item_row"))), {}
    names = _TESTS_ONLY.set(seen)
    try:
        results = spec.run(strategies, df_or_cache, initial_capital, options)
    finally:
        _LIVE_RUN.reset(token)
        _TESTS_ONLY.reset(names)
    if seen:  # a field of its own, like core_path: the engines' warnings stay comparable
        for row in results if isinstance(results, list) else [results]:
            row["tests_only"] = f"For tests only so far, live and paper trading do not take it yet: {'; '.join(seen)}"
    return results


def run(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float,
    options: Mapping[str, Any],
    run_python: Callable[[Any, Any, float, Any], Any],
) -> Any:
    """Run on the Rust core when it can run the whole backtest, else on the Python engine."""
    reason, known = _refusal(strategies, options), True
    if reason is None:
        try:
            return _mark(_run_rust(strategies, df_or_cache, initial_capital, options), "rust", None)
        except RustUnsupported as exc:
            reason, known = _in_words(str(exc), strategies, options)
    if options.get("shrink_to_fit") is not None and _core(options) != "rust_only":  # rust_only: fall_back raises with the reason
        raise ValueError(f"Settings ShrinkToFit runs on the Rust core only, which refused this run: {reason}")
    if options.get("idle_cash") is not None and _core(options) != "rust_only":  # rust_only: fall_back raises with the reason
        raise ValueError(f"Settings IdleCash runs on the Rust core only, which refused this run: {reason}")
    if options.get("currency") and _core(options) != "rust_only":  # rust_only: fall_back raises with the reason
        raise ValueError(f"Settings Currency runs on the Rust core only, which refused this run: {reason}")
    if options.get("_event_holdings"):  # never a Python fallback: Python has no event holdings record
        raise RustFallbackRefused(f"event holdings run on the Rust core only, which refused this run: {reason}")
    if fill_cap_groups(options) and _core(options) != "rust_only":  # rust_only: fall_back raises with the reason
        raise ValueError(f"StatsGroup MaxFillExp runs on the Rust core only, which refused this run: {reason}")
    if _core(options) != "rust_only" and any(
            (strategy.get("target_events") if isinstance(strategy, dict) else getattr(strategy, "target_events", None))
            is not None for strategy in (strategies if isinstance(strategies, (list, tuple)) else [strategies])):
        # event-timed targets: the Rust core only, never a Python fallback (rust_only: fall_back raises)
        raise ValueError(f"target_events runs on the Rust core only, which cannot run this one: {reason}")
    if known or _core(options) == "rust_only":  # a misspelled name: the Python engine says what is wrong with it
        fall_back(options, reason)
    return _mark(run_python(strategies, df_or_cache, initial_capital, dict(options)), "python", reason)


def _mark(results: Any, core: str, reason: str | None) -> Any:
    rows = results if isinstance(results, list) else [results]
    for row in rows:
        if isinstance(row, dict):
            row["core_path"] = core
            if reason is not None:
                row["core_fallback"] = {"requested": "rust", "reason": reason}
    return results
