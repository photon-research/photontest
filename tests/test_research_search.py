"""Task 5 — Searcher protocol + genetic/Bayesian implementations + optimize(searcher=) wiring (§4.a P1).

make_searcher serves ONLY the adaptive methods (genetic, bayesian) and raises ValueError for anything
else (grid/random are the optimizer's own pre-enumerated path). Searchers are seeded + deterministic +
direction-aware; the Bayesian one has a pure-python fallback that runs without optuna. optimize() gains
a searcher= param and a method="genetic"|"bayesian" dispatch path that drives the eval loop through
ask()/tell() while keeping the OptimizeResult shape unchanged.
"""
from __future__ import annotations

import pytest

from photontest.research.search import make_searcher


def _rugged(cfg):  # multimodal objective with a sharp global optimum at x=37
    x = cfg["x"]
    return -abs(x - 37) + 5 * (x % 7 == 0)


class _RandomBaseline:
    """A plain seeded random sampler over the same ParamSpace — the comparison floor.
    make_searcher does NOT serve 'random' (the optimizer's own grid/random path does)."""

    def __init__(self, ps, n_iter, seed):
        import random
        self.r = random.Random(seed); self.ps = ps; self.left = n_iter; self.best = None

    def ask(self):
        if self.left <= 0:
            return None
        self.left -= 1
        lo, hi = self.ps["x"]; return {"x": self.r.randint(lo, hi)}

    def tell(self, cfg, obj):
        if self.best is None or obj > self.best:
            self.best = obj


def _drive(s, fn):
    seen = []
    while True:
        cfg = s.ask()
        if cfg is None:
            break
        s.tell(cfg, fn(cfg)); seen.append(fn(cfg))
    return seen


def _best(vals):
    return max(vals)


def test_make_searcher_rejects_non_adaptive_methods():
    with pytest.raises(ValueError):
        make_searcher("random", {"x": (0, 10)}, direction="max", n_iter=8, seed=0)
    with pytest.raises(ValueError):
        make_searcher("grid", {"x": (0, 10)}, direction="max", n_iter=8, seed=0)


def test_genetic_is_deterministic_for_seed():
    ps = {"x": (0, 100)}
    a = _drive(make_searcher("genetic", ps, direction="max", n_iter=60, seed=1), _rugged)
    b = _drive(make_searcher("genetic", ps, direction="max", n_iter=60, seed=1), _rugged)
    assert a == b   # local RNG, reproducible


def test_genetic_beats_random_on_rugged_budget():
    ps = {"x": (0, 100)}
    g = _best(_drive(make_searcher("genetic", ps, direction="max", n_iter=60, seed=3), _rugged))
    r = _best(_drive(_RandomBaseline(ps, n_iter=60, seed=3), _rugged))
    assert g >= r   # within a fixed eval budget genetic is >= random


def test_searcher_ask_returns_none_when_done():
    s = make_searcher("genetic", {"x": (0, 10)}, direction="max", n_iter=8, seed=0)
    seen = 0
    while True:
        cfg = s.ask()
        if cfg is None:
            break
        s.tell(cfg, cfg["x"]); seen += 1
    assert seen == 8


# --- Bayesian: determinism, direction, completion, optuna-absent pure-python fallback ---

def test_bayesian_is_deterministic_for_seed():
    ps = {"x": (0, 100)}
    a = _drive(make_searcher("bayesian", ps, direction="max", n_iter=40, seed=2), _rugged)
    b = _drive(make_searcher("bayesian", ps, direction="max", n_iter=40, seed=2), _rugged)
    assert a == b


def test_bayesian_respects_direction_min():
    ps = {"x": (0, 100)}
    vals = _drive(make_searcher("bayesian", ps, direction="min", n_iter=40, seed=4),
                  lambda c: abs(c["x"] - 37))   # minimize distance to 37
    # the incumbent it converges toward should be near the true minimum, not the max
    assert min(vals) <= 5


def test_bayesian_completes_budget():
    s = make_searcher("bayesian", {"x": (0, 10)}, direction="max", n_iter=12, seed=0)
    n = 0
    while True:
        c = s.ask()
        if c is None:
            break
        s.tell(c, c["x"]); n += 1
    assert n == 12


def test_bayesian_pure_python_when_optuna_absent(monkeypatch):
    # Force the optuna import to fail; the pure-python fallback must still run + be deterministic.
    import builtins
    import importlib
    real_import = builtins.__import__

    def _no_optuna(name, *a, **k):
        if name == "optuna" or name.startswith("optuna."):
            raise ModuleNotFoundError("No module named 'optuna'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_optuna)
    import photontest.research.search as S
    importlib.reload(S)
    ps = {"x": (0, 50)}
    a = _drive(S.make_searcher("bayesian", ps, direction="max", n_iter=30, seed=9), _rugged)
    b = _drive(S.make_searcher("bayesian", ps, direction="max", n_iter=30, seed=9), _rugged)
    assert a == b and len(a) == 30   # ran without optuna, reproducible


def test_optimize_dispatches_genetic_searcher(monkeypatch):
    # optimize(method="genetic") must route trials through the Searcher: every proposed config comes
    # from the genetic searcher (spied ask()) and n_trials == n_iter.
    from photontest.research import optimizer as OPT
    from photontest.research.optimizer import optimize
    from photontest.research.search import make_searcher

    # Fake engine: objective == the proposed x; equity curve encodes x so the metric is recoverable.
    def fake(strategies, cache, initial_capital, options=None):
        x = float(strategies[0]["x"])
        return {"equity_curve": [100.0, 100.0 + x], "final_equity": 100.0 + x,
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)

    # Spy on the genetic searcher's ask() to record every proposed config.
    proposed: list[dict] = []
    real_make = make_searcher

    def spy_make(method, ps, **kw):
        s = real_make(method, ps, **kw)
        real_ask = s.ask

        def ask():
            cfg = real_ask()
            if cfg is not None:
                proposed.append(dict(cfg))
            return cfg

        s.ask = ask
        return s

    monkeypatch.setattr(OPT, "make_searcher", spy_make)

    n_iter = 20
    res = optimize(
        lambda cfg: ([{"x": cfg["x"]}], {}), object(), {"x": (0, 100)},
        objective=lambda m, r: r["final_equity"], method="genetic",
        direction="max", n_iter=n_iter, seed=5,
    )
    assert res.method == "genetic"
    assert res.n_trials == n_iter
    # Every evaluated trial config was proposed by the genetic searcher (same configs, same order).
    assert [t.config for t in res.trials] == proposed
    assert len(proposed) == n_iter


def test_genetic_tolerates_copy_tell():
    # The production driver (optimizer._evaluate_searcher) tells the searcher a COPY of the config it
    # proposed: searcher.tell(dict(cfg), obj). The genetic searcher must still resolve each in-flight
    # proposal (drain its outstanding set) and select an elite — matching by value/order, NOT object
    # identity. A copy-driven run must populate the elite exactly like a same-object run.
    ps = {"x": (0, 100)}

    def drive_copy(s):
        while True:
            cfg = s.ask()
            if cfg is None:
                break
            s.tell(dict(cfg), _rugged(cfg))   # COPY, as the optimizer does
        return s

    same = make_searcher("genetic", ps, direction="max", n_iter=60, seed=3)
    _drive(same, _rugged)                      # same-object tell (test-style)
    copied = drive_copy(make_searcher("genetic", ps, direction="max", n_iter=60, seed=3))

    assert copied.elite, "copy-style tell must still populate the elite (genetic must adapt)"
    assert len(same.elite) == len(copied.elite)
    # No proposal may leak: every asked config must have been resolved by its tell().
    assert not copied._outstanding


def test_optimize_genetic_adapts_through_driver(monkeypatch):
    # The keystone path: genetic THROUGH optimize(method="genetic") over a multi-generation budget
    # must actually ADAPT (not silently degrade to random). The optimizer tells the searcher a COPY
    # of each config; if the searcher only matched by id() the elite would never populate and genetic
    # would equal random. We assert (a) the underlying searcher's elite gets populated and (b) genetic
    # finds an objective >= a same-budget random baseline on a rugged surface.
    from photontest.research import optimizer as OPT
    from photontest.research.optimizer import optimize
    from photontest.research.search import make_searcher

    # Fake engine: final_equity encodes the rugged objective of the proposed x, so the optimizer's
    # objective callable recovers exactly _rugged(cfg) (shifted into positive territory for equity).
    def fake(strategies, cache, initial_capital, options=None):
        x = float(strategies[0]["x"])
        score = -abs(x - 37) + 5 * (x % 7 == 0)
        return {"equity_curve": [100.0, 100.0 + score], "final_equity": 100.0 + score,
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)

    # Capture the actual searcher the optimizer builds so we can inspect its elite after the run.
    built: list = []
    real_make = make_searcher

    def capture_make(method, ps, **kw):
        s = real_make(method, ps, **kw)
        built.append(s)
        return s

    monkeypatch.setattr(OPT, "make_searcher", capture_make)

    ps = {"x": (0, 100)}
    n_iter = 60
    res = optimize(
        lambda cfg: ([{"x": cfg["x"]}], {}), object(), ps,
        objective=lambda m, r: r["final_equity"], method="genetic",
        direction="max", n_iter=n_iter, seed=3,
    )
    assert res.method == "genetic"
    assert res.n_trials == n_iter
    # The genetic searcher driven by the optimizer (copy-tell) must have ADAPTED, not stayed random.
    assert len(built) == 1
    assert built[0].elite, "genetic-through-optimizer must populate the elite (adaptive, not random)"

    # Same-budget random baseline on the identical rugged surface, scored the same way.
    import random as _r
    rng = _r.Random(3)
    rand_best = max(
        (100.0 + (-abs(x - 37) + 5 * (x % 7 == 0)))
        for x in (rng.randint(0, 100) for _ in range(n_iter))
    )
    assert res.best is not None
    assert res.best.objective >= rand_best   # within a fixed budget genetic >= random


def test_optimize_accepts_explicit_searcher(monkeypatch):
    # Passing an explicit searcher= drives the loop through it regardless of the default method.
    from photontest.research import optimizer as OPT
    from photontest.research.optimizer import optimize
    from photontest.research.search import make_searcher

    def fake(strategies, cache, initial_capital, options=None):
        x = float(strategies[0]["x"])
        return {"equity_curve": [100.0, 100.0 + x], "final_equity": 100.0 + x,
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    searcher = make_searcher("bayesian", {"x": (0, 50)}, direction="max", n_iter=15, seed=7)
    res = optimize(
        lambda cfg: ([{"x": cfg["x"]}], {}), object(), {"x": (0, 50)},
        objective=lambda m, r: r["final_equity"], searcher=searcher,
        direction="max", n_iter=15, seed=7,
    )
    assert res.n_trials == 15
    assert res.method == "searcher"
    assert res.best is not None and res.best.status == "ok"
