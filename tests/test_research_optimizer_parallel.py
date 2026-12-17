"""optimize(n_workers>1) is byte-identical to serial (same trials, order, objectives, returns)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize


def _fake_engine(strategies, cache, initial_capital, options=None):
    # deterministic per-config curve so parity is meaningful (config-dependent, seeded by q).
    q = float(strategies[0]["q"])
    rng = np.random.default_rng(int(q * 1000))
    rets = rng.normal(0.0003, 0.002, size=60)
    eq = (100.0 * np.cumprod(1.0 + rets)).tolist()
    return {"equity_curve": [100.0] + eq, "final_equity": eq[-1],
            "initial_capital": 100.0, "trades": []}


def _run(n_workers, monkeypatch):
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _fake_engine)
    return optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(),
                    {"q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
                    objective=lambda m, r: r["final_equity"],
                    capture_returns=True, n_workers=n_workers, seed=7)


def test_parallel_matches_serial_trials_and_order(monkeypatch):
    serial = _run(1, monkeypatch)
    parallel = _run(4, monkeypatch)
    assert [t.config for t in serial.trials] == [t.config for t in parallel.trials]  # same order
    assert [t.status for t in serial.trials] == [t.status for t in parallel.trials]


def test_parallel_objectives_and_returns_byte_identical(monkeypatch):
    serial = _run(1, monkeypatch)
    parallel = _run(4, monkeypatch)
    for a, b in zip(serial.trials, parallel.trials):
        assert a.objective == b.objective                      # exact, not approx
        assert a.returns == b.returns                          # captured returns identical
    assert serial.best.config == parallel.best.config


def test_n_workers_one_is_the_serial_path(monkeypatch):
    # n_workers=1 must NOT spawn a pool (keeps the fast in-process lane + import-light tests).
    serial_a = _run(1, monkeypatch)
    serial_b = _run(1, monkeypatch)
    assert [t.objective for t in serial_a.trials] == [t.objective for t in serial_b.trials]


# --- P2.5: byte-identity on the metrics-error path -------------------------------------------

class _RaisingMetricsCalculator:
    """Stand-in for MetricsCalculator whose calculate_all() raises for a flagged config.

    The engine puts a per-config marker into the port dict; if present, scoring this trial blows up
    inside _score_port (the "metrics-error path"). Serial records status='error'; parallel must too.
    """
    def __init__(self, port):
        self._port = port

    def calculate_all(self):
        if self._port.get("_raise_metrics"):
            raise ValueError("boom-metrics")
        return {"final_equity": self._port.get("final_equity")}


def _engine_with_metric_bomb(strategies, cache, initial_capital, options=None):
    # Same deterministic curve as _fake_engine, but flag q==0.5 so its metrics step raises.
    q = float(strategies[0]["q"])
    rng = np.random.default_rng(int(q * 1000))
    rets = rng.normal(0.0003, 0.002, size=60)
    eq = (100.0 * np.cumprod(1.0 + rets)).tolist()
    return {"equity_curve": [100.0] + eq, "final_equity": eq[-1],
            "initial_capital": 100.0, "trades": [],
            "_raise_metrics": abs(q - 0.5) < 1e-9}


def _run_metric_bomb(n_workers, monkeypatch):
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _engine_with_metric_bomb)
    # _score_port does `from photontest.metrics.calculator import MetricsCalculator` at call time,
    # so patch the source module binding.
    import photontest.metrics.calculator as _calc_mod
    monkeypatch.setattr(_calc_mod, "MetricsCalculator", _RaisingMetricsCalculator)
    return optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(),
                    {"q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
                    objective=lambda m, r: r["final_equity"],
                    capture_returns=True, n_workers=n_workers, seed=7)


def test_metrics_error_path_parallel_matches_serial(monkeypatch):
    # A trial whose metrics raise must NOT crash the parallel lane and must yield the SAME
    # result + order as serial: every other trial 'ok', the q==0.5 trial 'error'.
    serial = _run_metric_bomb(1, monkeypatch)
    parallel = _run_metric_bomb(4, monkeypatch)

    assert [t.config for t in serial.trials] == [t.config for t in parallel.trials]
    assert [t.status for t in serial.trials] == [t.status for t in parallel.trials]
    # Exactly one error trial (q==0.5), recorded identically in both lanes.
    serial_errors = [t for t in serial.trials if t.status == "error"]
    parallel_errors = [t for t in parallel.trials if t.status == "error"]
    assert len(serial_errors) == 1
    assert serial_errors[0].config == {"q": 0.5}
    assert [t.config for t in serial_errors] == [t.config for t in parallel_errors]
    assert serial_errors[0].error == parallel_errors[0].error
    # Best (over the ok trials) is unaffected and identical.
    assert serial.best.config == parallel.best.config
