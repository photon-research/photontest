from __future__ import annotations

import threading
import time
from pathlib import Path

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize


def _result_from_q(q: float) -> dict:
    return {
        "equity_curve": [100.0, 100.0 + q],
        "final_equity": 100.0 + q,
        "initial_capital": 100.0,
        "trades": [],
    }


def _parallel_barrier_engine(strategies, cache, initial_capital, options=None):
    strategy = strategies[0]
    q = float(strategy["q"])
    if q == 0.2:
        release_path = Path(strategy["release_path"])
        deadline = time.monotonic() + 10
        while not release_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("parallel progress barrier was not released")
            time.sleep(0.01)
    return _result_from_q(q)


def test_trial_callback_reports_real_progress_before_optimize_returns(monkeypatch):
    second_trial_release = threading.Event()
    first_progress = threading.Event()
    events = []
    outcome = {}

    def fake_engine(strategies, cache, initial_capital, options=None):
        q = float(strategies[0]["q"])
        if q == 0.2:
            assert second_trial_release.wait(2)
        return _result_from_q(q)

    def on_trial_complete(trial):
        events.append((trial.trial_id, trial.status))
        first_progress.set()

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)

    worker = threading.Thread(
        target=lambda: outcome.setdefault(
            "result",
            optimize(
                lambda cfg: ([{"q": cfg["q"]}], {}),
                object(),
                {"q": [0.1, 0.2]},
                objective=lambda metrics, result: result["final_equity"],
                on_trial_complete=on_trial_complete,
            ),
        ),
    )
    worker.start()
    assert first_progress.wait(2)
    assert worker.is_alive()
    assert events == [(0, "ok")]

    second_trial_release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert events == [(0, "ok"), (1, "ok")]
    assert outcome["result"].n_trials == 2


def test_parallel_trial_callback_reports_progress_as_workers_finish(monkeypatch, tmp_path):
    release_path = tmp_path / "release-second-trial"
    first_progress = threading.Event()
    events = []
    outcome = {}

    def on_trial_complete(trial):
        events.append((trial.trial_id, trial.status))
        first_progress.set()

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _parallel_barrier_engine)

    worker = threading.Thread(
        target=lambda: outcome.setdefault(
            "result",
            optimize(
                lambda cfg: ([{"q": cfg["q"], "release_path": str(release_path)}], {}),
                object(),
                {"q": [0.1, 0.2]},
                objective=lambda metrics, result: result["final_equity"],
                on_trial_complete=on_trial_complete,
                n_workers=2,
            ),
        ),
    )
    worker.start()
    try:
        assert first_progress.wait(8)
        assert worker.is_alive()
        assert events == [(0, "ok")]
    finally:
        release_path.touch()
        worker.join(10)

    assert not worker.is_alive()
    assert events == [(0, "ok"), (1, "ok")]
    assert outcome["result"].n_trials == 2


def test_trial_callback_failure_does_not_affect_optimization(monkeypatch):
    monkeypatch.setattr(
        OPT._eng,
        "run_backtest_advanced_fast",
        lambda strategies, cache, initial_capital, options=None: _result_from_q(
            float(strategies[0]["q"]),
        ),
    )

    def dropped_subscriber(_trial):
        raise RuntimeError("subscriber disconnected")

    result = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}),
        object(),
        {"q": [0.1, 0.2]},
        objective=lambda metrics, port: port["final_equity"],
        on_trial_complete=dropped_subscriber,
    )

    assert result.n_trials == 2
    assert [trial.status for trial in result.trials] == ["ok", "ok"]


def test_trial_callback_can_drive_cooperative_cancellation(monkeypatch):
    events = []
    monkeypatch.setattr(
        OPT._eng,
        "run_backtest_advanced_fast",
        lambda strategies, cache, initial_capital, options=None: _result_from_q(
            float(strategies[0]["q"]),
        ),
    )

    result = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}),
        object(),
        {"q": [0.1, 0.2, 0.3]},
        objective=lambda metrics, port: port["final_equity"],
        on_trial_complete=events.append,
        should_cancel=lambda: len(events) >= 1,
    )

    assert result.cancelled is True
    assert [trial.trial_id for trial in events] == [0]
    assert result.n_trials == 1
