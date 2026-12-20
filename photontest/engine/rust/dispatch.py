"""Choose the core for one backtest and record the choice on the results."""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any

from photontest.engine import orders_mode, session
from photontest.engine.step_inputs import STEP_INPUT_OPTIONS

ORDERS_STEP_INPUTS = ("account_value", "close_decision_bar", "close_settlements", "fill_corrections",
                      "missed_open_rows", "seed", "stale_symbols")
_CLOSE_INPUTS = ("close_decision_bar", "close_settlements")


class RustUnsupported(Exception):
    """The Rust core cannot run this backtest exactly; the Python engine runs it instead."""


class RustFallbackRefused(RuntimeError):
    """``core="rust_only"``: the Rust core cannot run this backtest, and falling back to Python is not allowed."""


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
    """``run_backtest`` without ``core``: the backtest default, except that Orders runs, step sessions and live step
    inputs keep the Python engine silently, with ``options`` untouched (owner decision 2026-11-25)."""
    if _core(options) is not None or session._ACTIVE.get() is not None or orders_mode._ACTIVE.get() is not None:
        return options
    if isinstance(options, Mapping) and any(options.get(key) is not None for key in STEP_INPUT_OPTIONS):
        return options
    return with_backtest_default(options)


def _refusal(strategies: Any, options: Mapping[str, Any]) -> str | None:
    """Reasons that never reach the lowering: paths that always stay on the Python engine."""
    if session._ACTIVE.get() is not None:
        return "StepSession runs on the Python engine"
    orders = orders_mode._ACTIVE.get() is not None
    for key in STEP_INPUT_OPTIONS:
        if orders and _core(options) == "rust_only" and key in ORDERS_STEP_INPUTS and (
                key not in _CLOSE_INPUTS or _close_inputs_supported()):
            continue
        if options.get(key) is not None:
            return f"live step input {key} runs on the Python engine"
    if orders and _core(options) != "rust_only":
        return "next-bar orders run on the Python engine"
    for strategy in strategies if isinstance(strategies, (list, tuple)) else [strategies]:
        if callable(getattr(strategy, "on_bar", None)) or callable(getattr(strategy, "compile_targets", None)):
            return "Python strategy hooks run on the Python engine"
    try:
        import photon_rust_core  # noqa: F401
    except ImportError:
        return "the Rust core is not installed (photon_rust_core)"
    return None


def _close_inputs_supported() -> bool:
    """The installed core runs the close step inputs (an older build leaves them to Python)."""
    try:
        import photon_rust_core
    except ImportError:
        return False
    return bool(getattr(photon_rust_core, "supports_orders_close_inputs", False))


_warned_reasons: set[str] = set()
_stale_note: str | None = None


def _stale_core_note() -> str:
    """In a source checkout, a refusal from a Rust core built from other sources may be gone in the current ones: say
    so ("" otherwise). The same digest check as ``photontest doctor``; computed once per process."""
    global _stale_note
    if _stale_note is None:
        from photontest import doctor

        root, note = doctor.source_root(), ""
        if root is not None:
            import photon_rust_core

            installed = getattr(photon_rust_core, "SOURCE_DIGEST", None)
            if installed != doctor.rust_source_digest(root / "rust_core"):
                note = (" (the installed Rust core was built from different sources than rust_core/: run pip "
                        "install ./rust_core and try again)")
        _stale_note = note
    return _stale_note


def fall_back(options: Mapping[str, Any], reason: str) -> None:
    """A requested Rust run goes to Python: raise for ``rust_only``, else warn and let the caller run Python."""
    if _core(options) == "rust_only":
        raise RustFallbackRefused(f"core='rust_only': the Rust core cannot run this backtest: {reason}")
    # Once per reason per process: Python's own once-per-location memory is reset whenever any code changes the
    # warning filters, which pandas does inside every run, so a 5,000-trial optimization would print 5,000 lines.
    if reason not in _warned_reasons:
        warnings.warn(f"Rust core fell back to Python: {reason}", CoreFallbackWarning, stacklevel=3)
        _warned_reasons.add(reason)


def _run_rust(strategies: Any, df_or_cache: Any, initial_capital: float, options: Mapping[str, Any]) -> Any:
    from photontest.engine.rust import spec

    return spec.run(strategies, df_or_cache, initial_capital, options)


def run(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float,
    options: Mapping[str, Any],
    run_python: Callable[[Any, Any, float, Any], Any],
) -> Any:
    """Run on the Rust core when it can run the whole backtest, else on the Python engine."""
    reason = _refusal(strategies, options)
    if reason is None:
        try:
            return _mark(_run_rust(strategies, df_or_cache, initial_capital, options), "rust", None)
        except RustUnsupported as exc:
            reason = str(exc) + _stale_core_note()
    if options.get("shrink_to_fit") is not None:
        raise ValueError(f"Settings ShrinkToFit runs on the Rust core only, which refused this run: {reason}")
    if fill_cap_groups(options) and _core(options) != "rust_only":  # rust_only: fall_back raises with the reason
        raise ValueError(f"StatsGroup MaxFillExp runs on the Rust core only, which refused this run: {reason}")
    if _core(options) != "rust_only" and any(
            (strategy.get("target_events") if isinstance(strategy, dict) else getattr(strategy, "target_events", None))
            is not None for strategy in (strategies if isinstance(strategies, (list, tuple)) else [strategies])):
        # event-timed targets: the Rust core only, never a Python fallback (rust_only: fall_back raises)
        raise ValueError(f"target_events runs on the Rust core only, which cannot run this one: {reason}")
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
