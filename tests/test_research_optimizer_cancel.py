"""P1.11: cooperative cancellation in the core optimizer.

``optimize(..., should_cancel=...)`` polls the callback BETWEEN trials and stops dispatching new
trials once it returns True. The returned ``OptimizeResult.cancelled`` flag is True, and the engine
is NOT called for the trials past the cancel point (the whole point: a slow run actually stops
within N trials, it does not run to completion).
"""
from __future__ import annotations

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize


def _result_from_q(q):
    return {"equity_curve": [100.0, 100.0 + q], "final_equity": 100.0 + q,
            "initial_capital": 100.0, "trades": []}


def _parallel_result_engine(strategies, cache, initial_capital, options=None):
    return _result_from_q(float(strategies[0]["q"]))


def test_should_cancel_stops_serial_within_n_trials(monkeypatch):
    calls = {"n": 0}

    def fake(strategies, cache, initial_capital, options=None):
        calls["n"] += 1
        return _result_from_q(float(strategies[0]["q"]))

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)

    # Cancel as soon as 2 trials have run; the remaining 6 configs must NOT be evaluated.
    res = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}), object(),
        {"q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
        objective=lambda m, r: r["final_equity"],
        should_cancel=lambda: calls["n"] >= 2,
    )
    assert res.cancelled is True
    # stopped within a couple trials of the cancel point — NOT all 8
    assert calls["n"] <= 3
    assert res.n_trials < 8


def test_no_cancel_runs_all_trials_and_flag_false(monkeypatch):
    monkeypatch.setattr(
        OPT._eng, "run_backtest_advanced_fast",
        lambda s, c, ic, options=None: _result_from_q(float(s[0]["q"])),
    )
    res = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.1, 0.2, 0.3]},
        objective=lambda m, r: r["final_equity"],
        should_cancel=lambda: False,
    )
    assert res.cancelled is False
    assert res.n_trials == 3


def test_should_cancel_stops_parallel(monkeypatch):
    # Pre-cancelled: no trial should be dispatched to the pool at all.
    monkeypatch.setattr(
        OPT._eng, "run_backtest_advanced_fast",
        lambda s, c, ic, options=None: _result_from_q(float(s[0]["q"])),
    )
    res = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.1, 0.2, 0.3, 0.4]},
        objective=lambda m, r: r["final_equity"],
        n_workers=2, should_cancel=lambda: True,
    )
    assert res.cancelled is True
    assert res.n_trials == 0


def test_parallel_cancel_after_completion_bounds_dispatch(monkeypatch):
    built = []
    cancel = {"requested": False}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _parallel_result_engine)

    def build(cfg):
        built.append(cfg["q"])
        return ([{"q": cfg["q"]}], {})

    def completed(_trial):
        cancel["requested"] = True

    res = optimize(
        build,
        object(),
        {"q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
        objective=lambda m, r: r["final_equity"],
        n_workers=2,
        should_cancel=lambda: cancel["requested"],
        on_trial_complete=completed,
    )

    assert res.cancelled is True
    assert 1 <= res.n_trials <= 2
    assert len(built) <= 2
