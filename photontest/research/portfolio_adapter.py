"""P3-D4: portfolio/param adapter bridging a GUI PortfolioConfig to the headless research
optimizers (``optimize`` / ``walk_forward_optimize``).

This is the missing "portfolio/param adapter" that made research-grade ``run_optimize`` /
``run_walk_forward_optimize`` a follow-on: the research functions want a ``build(config) ->
(strategies, engine_options)`` callback + a ``SharedDataCache``/DataFrame, but agents speak in terms
of a saved ``PortfolioConfig`` + a JSON ``param_space``. This module is that bridge.

Param-space semantics: a key targets either a Photon engine option or a declared strategy variable.
Each candidate is built from an isolated portfolio snapshot, resolved through the canonical RunSpec
identity path, and handed to the engine with that identity attached to its trial receipt.

Recon-neutral: no engine edits; the engine is called as a black box via the research package, and the
data cache is read-only across trials (the expensive cache is built once and shared).
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any, Callable, Optional

from .optimizer import CandidateBuild, OptimizeResult, optimize
from .provenance import identity
from .reporting import _jsonable, is_oos_metrics
from .types import parse_param_target
from ..vars_substitute import STRATEGY_VAR_FIELDS
from .walk_forward import (
    DEFAULT_WFO_WARMUP_BARS, CVOptimizeResult, WFOResult, cross_validated_optimize,
    walk_forward_optimize,
)

# build: config dict -> (strategies, engine_options)
BuildFn = Callable[[dict], "tuple[Any, Optional[dict]]"]


# --------------------------------------------------------------------------- params

def _allowed_engine_keys() -> "frozenset[str]":
    """The engine's authoritative option-key set (same set strict validation checks against)."""
    from photontest.engine.options import _PHOTON_ALLOWED_KEYS
    return frozenset(_PHOTON_ALLOWED_KEYS)


def _check_engine_key(key: str, allowed: "frozenset[str]") -> None:
    if key not in allowed:
        raise ValueError(
            f"{key!r} is not a Photon engine option (cannot be optimized). Engine options only; "
            "run-spec fields like initial_capital/data_source/start_date are passed separately, and "
            "strategy parameters are a follow-on."
        )


def validate_param_space(
    param_space: dict, *, method: str = "grid", portfolio_config=None,
    param_targets: Optional[dict[str, str]] = None,
) -> list[str]:
    """Pre-validate a param space before a (potentially long) run, failing fast on a bad key/value.

    Each key is parsed via :func:`parse_param_target`, so it may be ``engine.<opt>``, a bare engine
    key (back-compat), or ``strategy.<id>.<var>``. Engine keys must be a Photon engine option, and
    every candidate value — validated in isolation — must pass the engine's strict validator. (Values
    are checked in isolation — NOT merged onto the portfolio's base options — because a portfolio's
    stored options may legitimately carry non-engine GUI keys whose presence would otherwise fail an
    unrelated valid swept key.) Strategy-var keys require ``portfolio_config`` and are validated to
    name an existing strategy that declares the var in its ``vars`` dict (engine value-validation does
    NOT apply — they are strategy-scoped, not engine options). A caller-supplied ``param_targets``
    (key -> ``"engine_option"`` | ``"strategy_var"``) overrides the prefix-derived routing, so a
    bare/ambiguous key can be FORCED to a strategy var (validated as one rather than as an engine
    option) — kept consistent with :func:`make_build_fn`'s routing so validation and the build agree.
    Returns [] (kept as a list for forward-compat with surfacing engine warnings); raises ValueError
    on an empty space, a non-engine key, an unknown/undeclared strategy var, a bad shape, or a value
    the engine rejects."""
    if not isinstance(param_space, dict) or not param_space:
        raise ValueError("param_space must be a non-empty dict of {engine_option: values}")
    from photontest.engine.options import validate_photon_options

    targets = _effective_targets(param_space, param_targets)
    allowed = _allowed_engine_keys()
    for key, vals in param_space.items():
        tgt = parse_param_target(key)
        kind = targets.get(key, tgt.kind)
        # grid: a list/tuple of discrete values; random: a (lo, hi) numeric tuple OR a list.
        if method == "random" and isinstance(vals, tuple) and len(vals) == 2 \
                and all(isinstance(x, (int, float)) for x in vals):
            candidates = list(vals)  # range endpoints — validate both ends
        elif isinstance(vals, (list, tuple)) and len(vals) > 0:
            candidates = list(vals)
        else:
            raise ValueError(
                f"param_space[{key!r}] must be a non-empty list (grid) "
                f"or a (lo, hi) numeric tuple (random)"
            )
        if kind == "strategy_var":
            _check_strategy_var(tgt, portfolio_config)
            continue  # strategy vars are not engine options; skip engine value-validation
        # engine option (bare key or "engine." prefix; parse_param_target strips the prefix)
        opt = tgt.name
        _check_engine_key(opt, allowed)
        for v in candidates:
            try:
                validate_photon_options({opt: v}, strict=True)
            except ValueError as exc:
                raise ValueError(f"param_space[{key!r}]={v!r} invalid: {exc}") from exc
    return []


def _check_strategy_var(tgt, portfolio_config) -> list[Any]:
    """Validate that a ``strategy.<id>.<var>`` target names a strategy declaring ``<var>``.

    ``<id>="*"`` matches every strategy; the var must be declared (in ``vars``) by at least one
    matched strategy. Raises ValueError when ``portfolio_config`` is missing, no strategy matches a
    named id, or no matched strategy declares the var."""
    if portfolio_config is None:
        raise ValueError(
            f"portfolio_config is required to validate strategy.* keys (got {tgt.strategy}.{tgt.name})"
        )
    strategies = list(getattr(portfolio_config, "strategies", None) or [])
    if tgt.strategy == "*":
        matched = strategies
    else:
        matched = [s for s in strategies if getattr(s, "name", None) == tgt.strategy]
        if not matched:
            raise ValueError(f"no strategy named {tgt.strategy!r} in portfolio")
    declaring = [s for s in matched if tgt.name in (getattr(s, "vars", None) or {})]
    if not declaring:
        raise ValueError(
            f"strategy {tgt.strategy!r} does not declare var {tgt.name!r}"
        )
    token = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tgt.name)}(?![A-Za-z0-9_])")
    if not any(
        token.search(str(getattr(strategy, field, "") or ""))
        for strategy in declaring
        for field in STRATEGY_VAR_FIELDS
    ):
        raise ValueError(
            f"strategy parameter {tgt.strategy}.{tgt.name} does not affect an executable expression"
        )
    return declaring


def _param_targets(param_space: dict) -> "dict[str, str]":
    """Map each param key to its routed kind (``"engine_option"`` | ``"strategy_var"``) so
    :func:`make_build_fn` routes strategy.* keys to strategy vars instead of engine options."""
    return {key: parse_param_target(key).kind for key in (param_space or {})}


def _effective_targets(
    param_space: dict, param_targets: Optional[dict[str, str]],
) -> "dict[str, str]":
    """Prefix-derived routing (:func:`_param_targets`) with a caller-supplied ``param_targets``
    overlaid on top (non-empty values win). This is the single source of routing truth shared by
    :func:`validate_param_space`, :func:`optimize_portfolio`, and the WFO/CV adapters so validation
    and the actual build never disagree — a bare/ambiguous key the caller forces to ``"strategy_var"``
    is validated AND built as a strategy var, not silently dropped onto the engine-option path."""
    targets = _param_targets(param_space)
    if param_targets:
        targets.update({k: v for k, v in param_targets.items() if v})
    return targets


def make_build_fn(
    portfolio_config,
    *,
    base_engine_options: Optional[dict] = None,
    param_targets: Optional[dict[str, str]] = None,
    sample_descriptor: Optional[dict] = None,
) -> BuildFn:
    """Return ``build(config) -> (strategies, engine_options)`` for the research optimizers.

    Strategies are rebuilt fresh from the portfolio on every call (cheap; avoids any cross-trial
    state leakage if the engine mutates strategy objects). Each config's engine-option overrides are
    validated against the engine's allowed keys and merged onto ``base_engine_options`` (defaults to
    the portfolio's own options).

    ``param_targets`` routes individual param keys (P0): a key mapped to ``"strategy_var"`` overrides
    the matching strategy's ``vars[<name>]`` (``strategy.<id>.<var>``, ``<id>="*"`` = every strategy)
    instead of becoming an engine option; a key mapped to ``"engine_option"`` (or absent from
    ``param_targets``) keeps today's engine-option path. The kind in ``param_targets`` is authoritative
    when present; otherwise it is inferred from the key prefix via :func:`parse_param_target` (a bare
    key stays an engine option, preserving the pre-P0 engine-options-only space). The engine-only path
    (no ``strategy_var`` keys) is byte-identical to the prior behaviour."""
    from photontest.app_services.adapters.photontest_adapter import (
        build_advanced_strategies_from_config,
    )

    # Validate up-front so an empty portfolio fails at build-fn construction, not mid-sweep.
    if not getattr(portfolio_config, "strategies", None):
        raise ValueError("portfolio_config has no strategies")
    from photontest.engine.rust.dispatch import with_backtest_default

    base = with_backtest_default(base_engine_options if base_engine_options is not None
                                 else (getattr(portfolio_config, "engine_options", None) or {}))
    allowed = _allowed_engine_keys()
    targets = dict(param_targets or {})

    def build(config: dict):
        engine_overrides: dict = {}
        # var_overrides: strategy id ("*" = all) -> {var_name: str(value)}
        var_overrides: dict[str, dict[str, str]] = {}
        for key, value in (config or {}).items():
            tgt = parse_param_target(key)
            kind = targets.get(key, tgt.kind)
            if kind == "strategy_var":
                var_overrides.setdefault(tgt.strategy, {})[tgt.name] = str(value)
            else:
                opt = tgt.name  # strips an "engine." prefix; bare keys are unchanged
                _check_engine_key(opt, allowed)
                engine_overrides[opt] = value

        # Build every candidate from an isolated portfolio snapshot. Besides preventing
        # cross-trial state, this lets us resolve the exact canonical RunSpec identity
        # that corresponds to the strategies/options handed to the engine.
        cfg_copy = copy.deepcopy(portfolio_config)
        for sid, var_map in var_overrides.items():
            if sid == "*":
                matched = [
                    s for s in cfg_copy.strategies
                    if any(name in (getattr(s, "vars", None) or {}) for name in var_map)
                ]
            else:
                matched = [s for s in cfg_copy.strategies if getattr(s, "name", None) == sid]
                if not matched:
                    raise ValueError(f"no strategy named {sid!r} in portfolio")
            for s in matched:
                s.vars = {**(getattr(s, "vars", None) or {}), **var_map}
        strategies = build_advanced_strategies_from_config(cfg_copy)
        if not strategies:
            raise ValueError("portfolio_config produced no strategies")
        executed_options = {**base, **engine_overrides}

        # A few low-level adapter tests deliberately supply a minimal duck-typed
        # object to verify layering. Production entry points validate and pass a
        # PortfolioConfig, which is required for canonical RunSpec resolution.
        if not hasattr(cfg_copy, "to_json"):
            return CandidateBuild(
                strategies=strategies,
                options=executed_options,
                sample_descriptor=sample_descriptor,
            )

        from photontest.app_services.services.run_resolution import resolve_run_identity
        from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio

        # The caller may provide effective base options that differ from the saved
        # portfolio. Put those onto the candidate snapshot before applying this cell.
        cfg_copy.engine_options = dict(base)
        spec, _warnings, errors = build_run_spec_from_portfolio(
            cfg_copy,
            run_overrides=engine_overrides,
        )
        if errors:
            raise ValueError("invalid candidate RunSpec: " + "; ".join(errors))
        resolved = resolve_run_identity(spec, explicit=cfg_copy)
        return CandidateBuild(
            strategies=strategies,
            options=executed_options,
            executed_run_identity=resolved.run_hash,
            sample_descriptor=sample_descriptor,
        )

    return build


def build_full_history_sample_descriptor(cache: Any) -> dict:
    raw_dates = getattr(cache, "all_dates", None)
    raw_symbols = getattr(cache, "symbols", None)
    dates = list(raw_dates) if raw_dates is not None else []
    symbols = [str(symbol) for symbol in (list(raw_symbols) if raw_symbols is not None else [])]
    if dates:
        import pandas as pd

        start = pd.Timestamp(dates[0]).isoformat()
        end = pd.Timestamp(dates[-1]).isoformat()
    else:
        start = end = None
    return {
        "role": "in_sample",
        "start": start,
        "end": end,
        "warmup_bars": 0,
        "lineage": "provided_cache",
        "data_identity": identity({
            "dates": [str(value) for value in dates],
            "symbols": symbols,
        }),
    }


# --------------------------------------------------------------------------- run

def _apply_holdout(df_or_cache, portfolio_config, param_space, base_engine_options, holdout):
    """Seal or open the holdout (see :mod:`photontest.research.holdout`) before any trial runs."""
    if holdout.get("holdout_start") is None and not holdout.get("open_holdout") and not holdout.get("reopen"):
        return df_or_cache
    from photontest.shared_cache import SharedDataCache

    if isinstance(df_or_cache, SharedDataCache):
        raise ValueError("holdout_start needs the (date, symbol) DataFrame; a prebuilt "
                         "SharedDataCache cannot be clipped")
    from .holdout import apply_holdout
    from .trial_registry import strategy_hash

    config_hash = ""
    if holdout.get("open_holdout"):
        to_dict = getattr(portfolio_config, "to_dict", None)
        config_hash = strategy_hash({
            "portfolio": to_dict() if callable(to_dict) else repr(portfolio_config),
            "engine_options": dict(base_engine_options or {}),
            "param_space": param_space,
        })
    return apply_holdout(df_or_cache, config_hash=config_hash, **holdout)[0]


def optimize_portfolio(
    portfolio_config,
    df_or_cache,
    param_space: dict,
    *,
    objective,
    base_engine_options: Optional[dict] = None,
    method: str = "grid",
    direction: Optional[str] = None,
    n_iter: int = 50,
    seed: int = 0,
    max_trials: int = 5000,
    initial_capital: Optional[float] = None,
    capture_returns: bool = False,
    n_workers: int = 1,
    param_targets: Optional[dict[str, str]] = None,
    holdout_start: Optional[str] = None,
    open_holdout: Optional[str] = None,
    reopen: bool = False,
    holdout_key: Optional[str] = None,
    registry_path=None,
) -> OptimizeResult:
    """Optimize a PortfolioConfig over ``param_space`` on a single shared cache.

    ``df_or_cache`` is a MultiIndex (date, symbol) OHLCV DataFrame or a pre-built SharedDataCache;
    a DataFrame is converted to a cache ONCE so all trials share it (the whole point of D1).
    ``capture_returns`` keeps each trial's in-sample return series (needed by the overfitting gate);
    ``n_workers`` is threaded straight through to :func:`optimize` (the REAL process pool is Task 8a).
    ``param_targets`` (key -> ``"engine_option"`` | ``"strategy_var"``) overrides the prefix-derived
    routing and is threaded into BOTH validation and the build fn so a forced strategy-var key
    actually routes (not silently dropped).
    ``holdout_start`` (default off) ends the sample the bar before that date; ``open_holdout=
    "reason"`` keeps the full range and logs the opening under ``holdout_key`` in the trial
    registry at ``registry_path``, refusing a second look unless ``reopen=True``."""
    targets = _effective_targets(param_space, param_targets)
    validate_param_space(
        param_space, method=method, portfolio_config=portfolio_config, param_targets=targets,
    )
    holdout = dict(holdout_start=holdout_start, open_holdout=open_holdout, reopen=reopen,
                   holdout_key=holdout_key, registry_path=registry_path)
    df_or_cache = _apply_holdout(df_or_cache, portfolio_config, param_space, base_engine_options, holdout)
    cache = _as_cache(df_or_cache)
    sample_descriptor = build_full_history_sample_descriptor(cache)
    build = make_build_fn(
        portfolio_config,
        base_engine_options=base_engine_options,
        param_targets=targets,
        sample_descriptor=sample_descriptor,
    )
    cap = float(initial_capital if initial_capital is not None
                else getattr(portfolio_config, "initial_capital", 100_000.0))
    return optimize(
        build, cache, param_space,
        objective=objective, method=method, direction=direction,
        initial_capital=cap, n_iter=n_iter, seed=seed, max_trials=max_trials,
        capture_returns=capture_returns, n_workers=n_workers,
        sample_descriptor=sample_descriptor,
    )


def walk_forward_optimize_portfolio(
    portfolio_config,
    df,
    param_space: dict,
    *,
    objective,
    base_engine_options: Optional[dict] = None,
    method: str = "grid",
    direction: Optional[str] = None,
    n_windows: int = 3,
    anchored: bool = True,
    warmup_bars: int = DEFAULT_WFO_WARMUP_BARS,  # bars traded before each OOS window (see walk_forward.py)
    n_iter: int = 50,
    seed: int = 0,
    max_trials: int = 5000,
    initial_capital: Optional[float] = None,
    capture_candidate_oos: bool = False,
    param_targets: Optional[dict[str, str]] = None,
    should_cancel=None,
    on_window_complete=None,
    holdout_start: Optional[str] = None,
    open_holdout: Optional[str] = None,
    reopen: bool = False,
    holdout_key: Optional[str] = None,
    registry_path=None,
) -> WFOResult:
    """Walk-forward optimize a PortfolioConfig over ``param_space``. ``df`` is the full-history
    MultiIndex OHLCV DataFrame; the research layer date-slices it per window (a cache cannot be
    sliced, so WFO takes a DataFrame, unlike :func:`optimize_portfolio`). ``param_targets`` overrides
    the prefix-derived routing in both validation and the build fn (see :func:`optimize_portfolio`).

    ``capture_candidate_oos`` (R1.2b, opt-in, default off): threaded straight to the core
    :func:`walk_forward_optimize` so the candidate x period OOS matrix lands on
    ``WFOResult.candidate_oos_returns`` and the overfit gate can compute honest RC/SPA/PBO (and the
    R1.2 DSR). Off keeps the standard path byte-identical; the gate then reports those stats as
    unavailable (explicit), not silently absent.
    ``holdout_start`` (default off) ends the sample the bar before that date; ``open_holdout=
    "reason"`` keeps the full range and logs the opening under ``holdout_key`` in the trial
    registry at ``registry_path``, refusing a second look unless ``reopen=True``."""
    targets = _effective_targets(param_space, param_targets)
    validate_param_space(
        param_space, method=method, portfolio_config=portfolio_config, param_targets=targets,
    )
    holdout = dict(holdout_start=holdout_start, open_holdout=open_holdout, reopen=reopen,
                   holdout_key=holdout_key, registry_path=registry_path)
    df = _apply_holdout(df, portfolio_config, param_space, base_engine_options, holdout)
    build = make_build_fn(
        portfolio_config, base_engine_options=base_engine_options, param_targets=targets,
    )
    cap = float(initial_capital if initial_capital is not None
                else getattr(portfolio_config, "initial_capital", 100_000.0))
    return walk_forward_optimize(
        build, df, param_space,
        objective=objective, method=method, direction=direction,
        n_windows=n_windows, anchored=anchored, warmup_bars=warmup_bars,
        initial_capital=cap, seed=seed, n_iter=n_iter, max_trials=max_trials,
        capture_candidate_oos=capture_candidate_oos,
        should_cancel=should_cancel,
        on_window_complete=on_window_complete,
    )


def cross_validated_optimize_portfolio(
    portfolio_config,
    df,
    param_space: dict,
    *,
    objective,
    base_engine_options: Optional[dict] = None,
    method: str = "grid",
    direction: Optional[str] = None,
    n_splits: int = 4,
    embargo_frac: float = 0.0,
    agg: str = "mean",
    n_iter: int = 50,
    seed: int = 0,
    max_trials: int = 5000,
    initial_capital: Optional[float] = None,
    capture_candidate_returns: bool = False,
    param_targets: Optional[dict[str, str]] = None,
    warmup_bars: int = DEFAULT_WFO_WARMUP_BARS,
    holdout_start: Optional[str] = None,
    open_holdout: Optional[str] = None,
    reopen: bool = False,
    holdout_key: Optional[str] = None,
    registry_path=None,
) -> CVOptimizeResult:
    """Cross-validate-optimize a PortfolioConfig over ``param_space`` with purged+embargoed K-fold.

    Mirrors :func:`walk_forward_optimize_portfolio`: ``df`` is the full-history MultiIndex OHLCV
    DataFrame (the research layer date-slices it per fold). Each config's selection score
    (``cv_score``) is the AGGREGATE (mean/median) of its objective over the K purged TRAINING
    samples; the validation (test-fold) objectives are reported separately and never choose a
    winner, so ``cv_score`` is not validation evidence (RES-10). ``param_targets`` overrides the
    prefix-derived
    routing in both validation and the build fn (see :func:`optimize_portfolio`). Returns a
    ``CVOptimizeResult``.

    ``capture_candidate_returns`` (R1.2b, opt-in, default off): threaded straight to the core
    :func:`cross_validated_optimize` so each scored config retains its per-fold OOS return SERIES
    (``CVScoredConfig.fold_returns``) and the overfit gate can build the candidate matrix for honest
    RC/SPA/PBO. Off keeps the standard path unchanged (the gate reports those stats as unavailable).
    ``holdout_start`` (default off) ends the sample the bar before that date; ``open_holdout=
    "reason"`` keeps the full range and logs the opening under ``holdout_key`` in the trial
    registry at ``registry_path``, refusing a second look unless ``reopen=True``."""
    targets = _effective_targets(param_space, param_targets)
    validate_param_space(
        param_space, method=method, portfolio_config=portfolio_config, param_targets=targets,
    )
    holdout = dict(holdout_start=holdout_start, open_holdout=open_holdout, reopen=reopen,
                   holdout_key=holdout_key, registry_path=registry_path)
    df = _apply_holdout(df, portfolio_config, param_space, base_engine_options, holdout)
    build = make_build_fn(
        portfolio_config, base_engine_options=base_engine_options, param_targets=targets,
    )
    cap = float(initial_capital if initial_capital is not None
                else getattr(portfolio_config, "initial_capital", 100_000.0))
    return cross_validated_optimize(
        build, df, param_space,
        objective=objective, method=method, direction=direction,
        n_splits=n_splits, embargo_frac=embargo_frac, agg=agg,
        initial_capital=cap, seed=seed, n_iter=n_iter, max_trials=max_trials,
        capture_candidate_returns=capture_candidate_returns,
        warmup_bars=warmup_bars,
    )


# Lowercase OHLCV aliases -> the engine's canonical single-letter columns. Loaders emit the canonical
# O,H,L,C,V (the data contract), so this only kicks in for a frame supplied with lowercase names.
_OHLCV_ALIASES = {"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V",
                  "o": "O", "h": "H", "l": "L", "c": "C", "v": "V"}


def _normalize_ohlcv_columns(df):
    """Rename lowercase/full-word OHLCV columns to the canonical O,H,L,C,V the cache requires, only
    for columns whose canonical target is not already present (so a canonical frame is untouched)."""
    have = set(df.columns)
    rename = {src: dst for src, dst in _OHLCV_ALIASES.items()
              if src in have and dst not in have}
    return df.rename(columns=rename) if rename else df


def _as_cache(df_or_cache):
    from photontest.shared_cache import SharedDataCache
    if isinstance(df_or_cache, SharedDataCache):
        return df_or_cache
    # Match the research package's convention (D1/D2 + walk_forward internals): plain from_df.
    return SharedDataCache.from_df(_normalize_ohlcv_columns(df_or_cache))


# --------------------------------------------------------------------------- serialize
# ``_jsonable`` / ``is_oos_metrics`` are centralized in ``reporting`` (§5.1) and imported above.


def _trial_dict(t, *, with_metrics: bool = False) -> dict:
    def _receipt_value(value):
        if isinstance(value, dict):
            return {str(k): _receipt_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_receipt_value(v) for v in value]
        return _jsonable(value)

    d = {
        "trial_id": int(t.trial_id),
        "config": {k: _jsonable(x) for k, x in (t.config or {}).items()},
        "parameters": {k: _jsonable(x) for k, x in (t.config or {}).items()},
        "objective": _jsonable(t.objective),
        "status": t.status,
        "candidate_id": getattr(t, "candidate_id", None),
        "executed_run_identity": getattr(t, "executed_run_identity", None),
        "sample_descriptor": _receipt_value(getattr(t, "sample_descriptor", None)),
        "runtime_seconds": _jsonable(getattr(t, "runtime_seconds", None)),
    }
    if t.error:
        d["error"] = str(t.error)
    if with_metrics and t.metrics:
        d["metrics"] = {k: _jsonable(x) for k, x in t.metrics.items()}
    return d


def serialize_optimize_result(res: OptimizeResult, *, top_n: int = 20) -> dict:
    """JSON-safe summary of an OptimizeResult: the best trial (with full metrics), the top-N trials
    by objective, status counts, and run metadata. Per-trial metric dicts are dropped for the
    non-best trials to bound the payload (the best carries them)."""
    status_counts: dict[str, int] = {}
    for t in res.trials:
        status_counts[t.status] = status_counts.get(t.status, 0) + 1

    ranked = sorted(
        res.ok_trials,
        key=lambda t: t.objective,
        reverse=(res.direction != "min"),
    )
    return {
        "method": res.method,
        "direction": res.direction,
        "seed": int(res.seed),
        "n_trials": int(res.n_trials),
        "truncated": bool(res.truncated),
        "status_counts": status_counts,
        "best": _trial_dict(res.best, with_metrics=True) if res.best is not None else None,
        "top_trials": [_trial_dict(t) for t in ranked[: max(0, int(top_n))]],
    }


def serialize_wfo_result(res: WFOResult, *, max_equity_points: int = 2000) -> dict:
    """JSON-safe WFO summary with independent windows and any valid hypothetical index."""
    def _metrics(m):
        # §5.1: full IS/OOS metric dict for the frozen winner, JSON-safe (None when absent).
        return {k: _jsonable(v) for k, v in m.items()} if isinstance(m, dict) and m else None

    windows = [
        {
            "index": int(w.index),
            "is_date_range": [str(x) for x in w.is_date_range],
            "oos_date_range": [str(x) for x in w.oos_date_range],
            "best_config": ({k: _jsonable(v) for k, v in w.best_config.items()}
                            if w.best_config else None),
            "is_objective": _jsonable(w.is_objective),
            "n_is_trials": int(w.n_is_trials),
            "oos_return": _jsonable(w.oos_return),
            "oos_opening_equity": _jsonable(getattr(w, "oos_opening_equity", None)),
            # §5.1: full IS/OOS metric blocks + walk-forward efficiency (OOS objective / IS objective)
            # per window — not just the objective, so the consumer can audit IS vs OOS degradation.
            "is_metrics": _metrics(getattr(w, "is_metrics", None)),
            "oos_metrics": _metrics(getattr(w, "oos_metrics", None)),
            # §5.1 grouped-by-metric pairing of the FULL IS/OOS metric set (the hard convention),
            # so the consumer never has to re-pair two separate dicts.
            "is_oos": is_oos_metrics(getattr(w, "is_metrics", None) or {},
                                     getattr(w, "oos_metrics", None) or {}),
            "wfe": _jsonable(getattr(w, "wfe", None)),
            "status": w.status,
            "training_sample": getattr(w, "training_sample", None),
            "oos_sample": getattr(w, "oos_sample", None),
        }
        for w in res.windows
    ]
    ok_returns = [w.oos_return for w in res.windows
                  if w.status == "ok" and w.oos_return is not None and math.isfinite(w.oos_return)]
    eq = list(res.oos_equity or [])
    if len(eq) > max_equity_points and max_equity_points > 0:
        step = math.ceil(len(eq) / max_equity_points)
        eq_out = [_jsonable(x) for x in eq[::step]]
        eq_out[-1] = _jsonable(eq[-1])
    else:
        eq_out = [_jsonable(x) for x in eq]

    summary = {
        "n_windows": int(res.n_windows),
        "anchored": bool(res.anchored),
        "windows": windows,
        "param_history": [{k: _jsonable(v) for k, v in (c or {}).items()} for c in res.param_history],
        "oos_equity": eq_out,
        "oos_dates": [str(d) for d in (res.oos_dates or [])][: len(eq_out)] if len(eq) <= max_equity_points else None,
        "n_ok_windows": len(ok_returns),
        "mean_wfe": _jsonable(getattr(res, "mean_wfe", None)),  # §5.1: mean WFE across OK windows
        "interpretation": getattr(res, "interpretation", "independent_window_diagnostic"),
        "aggregate_status": getattr(
            res, "aggregate_status", "hypothetical_independent_window_index"
        ),
        "aggregate_reason": getattr(res, "aggregate_reason", None),
        "aggregate_opening_equity": _jsonable(
            getattr(res, "aggregate_opening_equity", None)
        ),
    }
    if ok_returns:
        n = len(ok_returns)
        mean = sum(ok_returns) / n
        summary["oos_return_mean"] = _jsonable(mean)
        summary["oos_return_min"] = _jsonable(min(ok_returns))
        summary["oos_return_max"] = _jsonable(max(ok_returns))
        summary["oos_positive_window_ratio"] = _jsonable(
            sum(1 for r in ok_returns if r > 0) / n
        )
        opening = summary["aggregate_opening_equity"]
        base = opening if opening is not None else (eq[0] if eq else None)
        if (
            summary["aggregate_status"] == "hypothetical_independent_window_index"
            and eq and base
        ):
            summary["oos_total_return"] = _jsonable(
                eq[-1] / base - 1.0
            )
    return summary


def serialize_cv_result(res: CVOptimizeResult, *, top_n: int = 20) -> dict:
    """JSON-safe summary of a CVOptimizeResult: the cross-validated winner, the top-N configs by
    aggregate CV score, per-config fold scores, and run metadata. The winner is the config with the
    best mean/median OOS-fold objective (robust across periods), not the best single-window fit."""
    def _scored_dict(s) -> dict:
        return {
            "config": {k: _jsonable(v) for k, v in (s.config or {}).items()},
            "cv_score": _jsonable(s.cv_score),
            "fold_scores": [_jsonable(v) for v in (s.fold_scores or [])],
            "n_folds_scored": int(s.n_folds_scored),
            "selection_score": _jsonable(getattr(s, "selection_score", s.cv_score)),
            "validation_score": _jsonable(getattr(s, "validation_score", None)),
            "validation_fold_scores": [
                _jsonable(v) for v in (getattr(s, "validation_fold_scores", None) or [])
            ],
            "n_validation_folds": int(getattr(s, "n_validation_folds", 0)),
            "status": getattr(s, "status", "ok"),
        }

    cand = [s for s in res.scored if s.cv_score is not None and math.isfinite(s.cv_score)]
    ranked = sorted(cand, key=lambda s: s.cv_score, reverse=(res.direction != "min"))
    return {
        "method": "cv",
        "direction": res.direction,
        "agg": res.agg,
        "n_splits": int(res.n_splits),
        "n_configs": len(res.scored),
        "n_scored": len(cand),
        "best_config": ({k: _jsonable(v) for k, v in res.best_config.items()}
                        if res.best_config else None),
        "best_cv_score": _jsonable(res.best_cv_score),
        "status": getattr(res, "status", "ok"),
        "folds": getattr(res, "folds", []),
        "fold_winners": getattr(res, "fold_winners", []),
        "top_configs": [_scored_dict(s) for s in ranked[: max(0, int(top_n))]],
    }
