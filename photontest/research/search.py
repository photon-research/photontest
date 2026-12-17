# SPDX-License-Identifier: MIT
"""Adaptive parameter search (P1): genetic + Bayesian Searchers behind ``make_searcher``.

Ownership split (per the plan): the optimizer's own grid/random path enumerates configs up front;
``make_searcher`` serves ONLY the *adaptive* methods (``genetic``, ``bayesian``) and raises
``ValueError`` for anything else (including ``grid``/``random``). A Searcher exposes the ask/tell
loop (see ``photontest.research.types.Searcher``): ``ask()`` proposes the next config (or ``None``
when the eval budget is spent), ``tell(config, objective)`` feeds the realized score back so the
next proposal can adapt.

Determinism + "runs anywhere" (§9.2): every searcher owns a LOCAL ``random.Random(seed)`` (never the
global RNG) so a given (param_space, n_iter, seed) reproduces the exact proposal sequence, and the
Bayesian searcher is PURE-PYTHON by default — ``optuna`` is an optional accelerator behind an extra,
NEVER required. When ``optuna`` is importable the Bayesian path delegates to a seeded TPE study;
otherwise it falls back to seeded random exploration + local refinement around the incumbent. Both
honor ``direction`` ("max" | "min").
"""
from __future__ import annotations

import random as _random
from typing import Any, Optional

from .types import ParamSpace, Searcher

__all__ = ["make_searcher", "Searcher", "ParamSpace"]

_ADAPTIVE_METHODS = ("genetic", "bayesian")


# --------------------------------------------------------------------------------------------------
# param-space helpers (shared by both searchers; deterministic given a local RNG)
# --------------------------------------------------------------------------------------------------

def _is_numeric_bounds(spec: Any) -> bool:
    """A ``(lo, hi)`` numeric bound tuple (continuous unless both ends are ints -> discrete grid)."""
    return (
        isinstance(spec, tuple)
        and len(spec) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in spec)
    )


def _is_choices(spec: Any) -> bool:
    """A non-empty discrete choice list/tuple of explicit values."""
    return isinstance(spec, (list, tuple)) and len(spec) > 0 and not _is_numeric_bounds(spec)


def _validate_space(param_space: ParamSpace) -> None:
    if not param_space:
        raise ValueError("param_space must be a non-empty dict of key -> (lo, hi) | [choices]")
    for k, spec in param_space.items():
        if not (_is_numeric_bounds(spec) or _is_choices(spec)):
            raise ValueError(
                f"param_space[{k!r}] must be a (lo, hi) numeric tuple or a non-empty choice list, "
                f"got {spec!r}"
            )


def _sample_value(spec: Any, rng: _random.Random) -> Any:
    """Uniformly sample one value for a param spec (int bounds -> randint, float -> uniform)."""
    if _is_numeric_bounds(spec):
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return rng.randint(lo, hi)
        return rng.uniform(float(lo), float(hi))
    return rng.choice(list(spec))


def _sample_config(param_space: ParamSpace, rng: _random.Random) -> dict:
    return {k: _sample_value(spec, rng) for k, spec in param_space.items()}


def _better(a: float, b: float, direction: str) -> bool:
    """Is objective ``a`` strictly better than ``b`` for ``direction``?"""
    return a > b if direction != "min" else a < b


def _as_float(objective: Any) -> Optional[float]:
    try:
        v = float(objective)
    except (TypeError, ValueError):
        return None
    # NaN compares False against everything; treat as "no information".
    return None if v != v else v


def _pop_outstanding(outstanding: list, config: dict) -> Optional[Any]:
    """Resolve an in-flight proposal by VALUE/order, never object identity.

    The production driver (``optimizer._evaluate_searcher``) calls ``tell(dict(cfg), obj)`` with a
    COPY of the config the searcher proposed, so ``id(config)`` does not match the asked object. We
    therefore match the first outstanding entry whose stored config equals ``config`` (a plain dict
    ``==``); failing that — e.g. a caller mutated the dict before telling — we fall back to the OLDEST
    outstanding entry (FIFO), so a proposal is never leaked. Returns the entry's payload (the config
    for genetic, the ``(config, trial)`` pair for the optuna path) or ``None`` if nothing is pending.

    ``outstanding`` holds ``(config, payload)`` tuples and is mutated in place."""
    if not outstanding:
        return None
    for idx, (cfg, payload) in enumerate(outstanding):
        if cfg == config:
            outstanding.pop(idx)
            return payload
    return outstanding.pop(0)[1]


# --------------------------------------------------------------------------------------------------
# genetic: a μ+λ evolution strategy over the param space
# --------------------------------------------------------------------------------------------------

class _GeneticSearcher:
    """μ+λ evolution strategy. Generation 0 is random init; later generations mutate/crossover the
    elite (top ``mu`` by ``direction``). Continuous params take a clamped gaussian step; integer and
    discrete params take a neighbor-jump. All randomness is from a local ``random.Random(seed)`` so
    the proposal sequence is fully reproducible for a given (space, n_iter, seed)."""

    def __init__(self, param_space: ParamSpace, *, direction: str, n_iter: int, seed: int,
                 pop_size: int = 12, elite_frac: float = 0.34, **_kw: Any) -> None:
        _validate_space(param_space)
        self.ps = dict(param_space)
        self.direction = "min" if str(direction).lower() == "min" else "max"
        self.budget = max(0, int(n_iter))
        self.rng = _random.Random(seed)
        self.pop_size = max(2, int(pop_size))
        self.mu = max(1, int(round(self.pop_size * float(elite_frac))))
        self.proposed = 0
        self._queue: list[dict] = []      # configs proposed this generation, awaiting tell()
        self._scored: list[tuple[dict, float]] = []   # (config, objective) results this generation
        # In-flight proposals as ``(config, config)`` tuples, matched on tell() by VALUE/order — the
        # production driver tells a COPY, so id()-keying silently leaks every proposal (see
        # _pop_outstanding). FIFO order resolves the generation boundary even when copies collide.
        self._outstanding: list[tuple[dict, dict]] = []
        self.elite: list[tuple[dict, float]] = []      # carried-over elite from the prior generation

    # -- public Searcher protocol --
    def ask(self) -> Optional[dict]:
        if self.proposed >= self.budget:
            return None
        if not self._queue:
            self._queue = self._spawn_generation()
        cfg = self._queue.pop(0)
        self.proposed += 1
        self._outstanding.append((cfg, cfg))
        return cfg

    def tell(self, config: dict, objective: Any) -> None:
        obj = _as_float(objective)
        _pop_outstanding(self._outstanding, config)
        if obj is not None:
            self._scored.append((dict(config), obj))
        # Generation boundary: once every queued member has reported, select the new elite,
        # also when this last trial failed (RES-03).
        if not self._queue and not self._outstanding:
            self._select_elite()

    # -- internals --
    def _spawn_generation(self) -> list[dict]:
        if not self.elite:
            # Gen 0 (or no usable elite yet): random init.
            return [_sample_config(self.ps, self.rng) for _ in range(self.pop_size)]
        out: list[dict] = []
        # carry the single best elite forward unchanged (elitism keeps the incumbent reachable)
        out.append(dict(self.elite[0][0]))
        while len(out) < self.pop_size:
            p1 = self.rng.choice(self.elite)[0]
            p2 = self.rng.choice(self.elite)[0]
            child = self._crossover(p1, p2)
            child = self._mutate(child)
            out.append(child)
        return out

    def _crossover(self, a: dict, b: dict) -> dict:
        return {k: (a[k] if self.rng.random() < 0.5 else b[k]) for k in self.ps}

    def _mutate(self, cfg: dict) -> dict:
        out = dict(cfg)
        for k, spec in self.ps.items():
            if self.rng.random() >= 0.5:   # mutate roughly half the genes
                continue
            if _is_numeric_bounds(spec):
                lo, hi = spec
                if isinstance(lo, int) and isinstance(hi, int):
                    span = max(1, (hi - lo) // 4)
                    out[k] = min(hi, max(lo, int(out[k]) + self.rng.randint(-span, span)))
                else:
                    sigma = (float(hi) - float(lo)) / 6.0 or 1.0
                    out[k] = min(float(hi), max(float(lo), float(out[k]) + self.rng.gauss(0.0, sigma)))
            else:
                out[k] = self.rng.choice(list(spec))
        return out

    def _select_elite(self) -> None:
        pool = self._scored + self.elite
        pool.sort(key=lambda t: t[1], reverse=(self.direction != "min"))
        self.elite = pool[: self.mu]
        self._scored = []


# --------------------------------------------------------------------------------------------------
# bayesian: optuna TPE when available, else pure-python random + local refinement
# --------------------------------------------------------------------------------------------------

class _BayesianSearcher:
    """Sequential model-based search. When ``optuna`` is importable, delegates to a seeded TPE study
    (a real Bayesian sampler). Otherwise: a PURE-PYTHON fallback that explores with a seeded RNG for
    the first ``explore`` fraction of the budget, then refines locally around the incumbent (the
    best-so-far by ``direction``) — a Thompson-style random+local-refinement schedule. Deterministic
    and direction-aware in both modes."""

    def __init__(self, param_space: ParamSpace, *, direction: str, n_iter: int, seed: int,
                 explore_frac: float = 0.34, **_kw: Any) -> None:
        _validate_space(param_space)
        self.ps = dict(param_space)
        self.direction = "min" if str(direction).lower() == "min" else "max"
        self.budget = max(0, int(n_iter))
        self.seed = int(seed)
        self.rng = _random.Random(seed)
        self.explore_n = max(1, int(round(self.budget * float(explore_frac))))
        self.proposed = 0
        self.best: Optional[tuple[dict, float]] = None     # (config, objective) incumbent
        self._optuna = _try_make_optuna_study(seed, self.direction)
        # In-flight optuna proposals as ``(config, trial)`` tuples, matched on tell() by VALUE/order
        # (the driver tells a COPY, so id()-keying would never resolve a trial — see _pop_outstanding).
        self._outstanding: list[tuple[dict, Any]] = []

    # -- public Searcher protocol --
    def ask(self) -> Optional[dict]:
        if self.proposed >= self.budget:
            return None
        self.proposed += 1
        if self._optuna is not None:
            return self._ask_optuna()
        return self._ask_pure()

    def tell(self, config: dict, objective: Any) -> None:
        obj = _as_float(objective)
        if self._optuna is not None:
            self._tell_optuna(config, obj)
        if obj is None:
            return
        if self.best is None or _better(obj, self.best[1], self.direction):
            self.best = (dict(config), obj)

    # -- pure-python fallback --
    def _ask_pure(self) -> dict:
        # Explore first, then refine locally around the incumbent. Until an incumbent exists keep
        # exploring (so an all-None warmup never deadlocks into None proposals).
        if self.proposed <= self.explore_n or self.best is None:
            return _sample_config(self.ps, self.rng)
        return self._refine_around(self.best[0])

    def _refine_around(self, center: dict) -> dict:
        out: dict = {}
        for k, spec in self.ps.items():
            if _is_numeric_bounds(spec):
                lo, hi = spec
                if isinstance(lo, int) and isinstance(hi, int):
                    span = max(1, (hi - lo) // 8)
                    out[k] = min(hi, max(lo, int(center[k]) + self.rng.randint(-span, span)))
                else:
                    sigma = (float(hi) - float(lo)) / 10.0 or 1.0
                    out[k] = min(float(hi), max(float(lo), float(center[k]) + self.rng.gauss(0.0, sigma)))
            else:
                # neighbor-jump on a discrete axis: stay or step to an adjacent choice
                choices = list(spec)
                i = choices.index(center[k]) if center[k] in choices else self.rng.randrange(len(choices))
                if self.rng.random() < 0.5 and len(choices) > 1:
                    i = min(len(choices) - 1, max(0, i + self.rng.choice((-1, 1))))
                out[k] = choices[i]
        return out

    # -- optuna delegation (seeded TPE) --
    def _ask_optuna(self) -> dict:
        trial = self._optuna.ask()
        cfg: dict = {}
        for k, spec in self.ps.items():
            if _is_numeric_bounds(spec):
                lo, hi = spec
                if isinstance(lo, int) and isinstance(hi, int):
                    cfg[k] = trial.suggest_int(k, lo, hi)
                else:
                    cfg[k] = trial.suggest_float(k, float(lo), float(hi))
            else:
                cfg[k] = trial.suggest_categorical(k, list(spec))
        self._outstanding.append((cfg, trial))
        return cfg

    def _tell_optuna(self, config: dict, obj: Optional[float]) -> None:
        import optuna
        trial = _pop_outstanding(self._outstanding, config)
        if trial is None:
            return
        if obj is None:
            self._optuna.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            self._optuna.tell(trial, obj)


def _try_make_optuna_study(seed: int, direction: str):
    """Return a seeded optuna study, or ``None`` if optuna is not importable (pure-python fallback)."""
    try:
        import optuna
    except ModuleNotFoundError:
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    return optuna.create_study(
        direction="minimize" if direction == "min" else "maximize", sampler=sampler
    )


# --------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------

def make_searcher(
    method: str,
    param_space: ParamSpace,
    *,
    direction: str = "max",
    n_iter: int = 50,
    seed: int = 0,
    **kw: Any,
) -> Searcher:
    """Build an adaptive ``Searcher`` for ``method`` over ``param_space``.

    Supported methods: ``"genetic"``, ``"bayesian"`` only. ``"grid"``/``"random"`` (and any other
    name) raise ``ValueError`` — those are the optimizer's own pre-enumerated path, NOT searchers.
    The returned searcher owns a local ``random.Random(seed)`` and honors ``direction`` so a given
    (param_space, n_iter, seed) is fully reproducible."""
    m = str(method).lower().strip()
    if m == "genetic":
        return _GeneticSearcher(param_space, direction=direction, n_iter=n_iter, seed=seed, **kw)
    if m == "bayesian":
        return _BayesianSearcher(param_space, direction=direction, n_iter=n_iter, seed=seed, **kw)
    raise ValueError(
        f"make_searcher serves only adaptive methods {_ADAPTIVE_METHODS!r}; got {method!r}. "
        "grid/random are the optimizer's own enumerated path, not searchers."
    )


class SequentialSearcher:
    """Native ordered coordinate sweeps, rotating each list to its incumbent."""

    def __init__(self, choices: dict, defaults: dict, passes: int = 1):
        self.choices = {name: list(values) for name, values in choices.items()}
        self.current = dict(defaults)
        self.passes = int(passes)
        self.names = list(choices)
        self.pass_index = 0
        self.coordinate = 0
        self.values = []
        self.value_index = 0
        self.best_score = None
        self.best_value = None
        self.pending = None
        self.finished = not self.names or self.passes <= 0

    def ask(self):
        if self.pending is not None:
            raise RuntimeError('SequentialSearcher requires tell before ask')
        if self.finished:
            return None
        while not self.values or self.value_index >= len(self.values):
            if self.values:
                self.current[self.names[self.coordinate]] = self.best_value
                self.coordinate += 1
                if self.coordinate == len(self.names):
                    self.coordinate = 0
                    self.pass_index += 1
                    if self.pass_index == self.passes:
                        self.finished = True
                        return None
            name = self.names[self.coordinate]
            values = self.choices[name]
            pivot = values.index(self.current[name])
            self.values = values[pivot:] + values[:pivot]
            self.best_value = self.current[name]
            self.value_index = 0 if self.coordinate == 0 else 1
        name = self.names[self.coordinate]
        proposal = {**self.current, name: self.values[self.value_index]}
        self.pending = proposal
        return dict(proposal)

    def tell(self, config, objective):
        if self.pending is None or dict(config) != self.pending:
            raise ValueError('SequentialSearcher tell must match its proposal')
        name = self.names[self.coordinate]
        # Native unavailable initial score keeps the incumbent for that sweep.
        if self.value_index == 0:
            self.best_score = objective
        elif objective is not None and self.best_score is not None and objective > self.best_score:
            self.best_score = objective
            self.best_value = config[name]
        self.value_index += 1
        self.pending = None
