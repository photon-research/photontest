"""The setup scheduler: task order, the memory limit, nesting, errors and the settings."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from photontest.engine import setup_scheduler as ss
from photontest.engine.setup_scheduler import SetupScheduler, SetupTask, setup_scheduler, use_scheduler


def _sleeper(value, delay, log=None):
    def run():
        if log is not None:
            log.append(("start", value))
        time.sleep(delay)
        if log is not None:
            log.append(("end", value))
        return value
    return run


def test_results_come_back_in_task_order_whatever_finishes_first() -> None:
    delays = [0.05, 0.0, 0.03, 0.0, 0.02, 0.01, 0.0, 0.04]
    with use_scheduler(SetupScheduler(4)) as scheduler:
        results = scheduler.run([SetupTask(_sleeper(i, d)) for i, d in enumerate(delays)])
    assert results == list(range(len(delays)))


def test_one_worker_runs_the_tasks_in_order_in_the_calling_thread() -> None:
    seen = []
    tasks = [SetupTask(lambda i=i: seen.append((i, threading.get_ident())) or i) for i in range(5)]
    assert SetupScheduler(1).run(tasks) == list(range(5))
    assert seen == [(i, threading.get_ident()) for i in range(5)]


def test_running_estimates_stay_within_the_budget() -> None:
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def task(nbytes):
        def run():
            with lock:
                state["now"] += nbytes
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.02)
            with lock:
                state["now"] -= nbytes
            return nbytes
        return SetupTask(run, nbytes)

    sizes = [40, 30, 30, 20, 50, 10, 10, 60, 40]
    with use_scheduler(SetupScheduler(8, memory_budget=100)) as scheduler:
        assert scheduler.run([task(size) for size in sizes]) == sizes
    assert state["peak"] <= 100
    assert scheduler.peak_in_use <= 100
    assert scheduler.peak_in_use > 60  # several tasks did run together


def test_the_budget_is_a_share_of_the_memory_available_when_a_batch_starts(monkeypatch) -> None:
    available = iter([1000, 200])
    monkeypatch.setattr(ss, "available_memory", lambda: next(available))
    for budget in (500, 100):
        running, peak, state = [0], [0], threading.Condition()

        def run():
            # Each task waits until the budget's share runs together (or 10 s pass), so the
            # overlap does not depend on thread start times on a loaded box (DECISIONS 529).
            with state:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                state.notify_all()
                state.wait_for(lambda: peak[0] >= budget // 100, timeout=10)
                running[0] -= 1

        with use_scheduler(SetupScheduler(8, memory_fraction=0.5)) as scheduler:
            scheduler.run([SetupTask(run, 100) for _ in range(8)])
        assert peak[0] == budget // 100 and scheduler.peak_in_use == budget


def test_a_task_larger_than_the_budget_runs_alone() -> None:
    log = []
    tasks = [SetupTask(_sleeper("a", 0.02, log), 10), SetupTask(_sleeper("big", 0.03, log), 500),
             SetupTask(_sleeper("b", 0.02, log), 10)]
    with use_scheduler(SetupScheduler(4, memory_budget=100)) as scheduler:
        assert scheduler.run(tasks) == ["a", "big", "b"]
    start, end = log.index(("start", "big")), log.index(("end", "big"))
    assert log.index(("end", "a")) < start
    assert all(entry[1] == "big" for entry in log[start:end + 1])


def test_the_first_failing_task_in_order_raises() -> None:
    def fail(message, delay):
        def run():
            time.sleep(delay)
            raise ValueError(message)
        return SetupTask(run)

    with use_scheduler(SetupScheduler(4)) as scheduler:
        with pytest.raises(ValueError, match="first"):
            scheduler.run([SetupTask(lambda: 1), fail("first", 0.05), fail("second", 0.0)])


def test_tasks_inside_a_task_run_serially_in_its_thread() -> None:
    def inner():
        scheduler = ss.current_scheduler()
        threads = scheduler.run([SetupTask(threading.get_ident) for _ in range(3)])
        return threads, threading.get_ident(), len(scheduler.column_blocks(100))

    with use_scheduler(SetupScheduler(4)) as scheduler:
        for threads, own, blocks in scheduler.run([SetupTask(inner) for _ in range(3)]):
            assert set(threads) == {own}
            assert blocks == 1


def test_column_blocks_cover_every_column_once() -> None:
    blocks = SetupScheduler(2).column_blocks(18)  # four blocks per worker
    assert [(item.start, item.stop) for item in blocks] == [
        (0, 2), (2, 4), (4, 6), (6, 9), (9, 11), (11, 13), (13, 15), (15, 18)]
    assert SetupScheduler(16).column_blocks(3) == [slice(0, 1), slice(1, 2), slice(2, 3)]
    assert SetupScheduler(1).column_blocks(10) == [slice(0, 10)]


def test_outside_a_run_the_scheduler_is_serial() -> None:
    assert ss.current_scheduler().workers == 1


def test_defaults_and_settings(monkeypatch) -> None:
    monkeypatch.setenv(ss.POOLED_WORKER_ENV, "")
    monkeypatch.setattr(ss, "physical_cores", lambda: 12)
    monkeypatch.setattr(ss, "available_memory", lambda: 8 << 30)
    default = setup_scheduler({})
    assert (default.workers, default.memory_fraction) == (4, 0.5)
    monkeypatch.setattr(ss, "physical_cores", lambda: 3)
    assert setup_scheduler({}).workers == 3
    monkeypatch.setattr(ss, "physical_cores", lambda: 12)
    assert setup_scheduler({"parallel_indicators": False}).workers == 1
    assert setup_scheduler({"max_workers": 7}).workers == 7
    assert setup_scheduler({"setup_memory_fraction": 0.25}).memory_fraction == 0.25
    for bad in ({"parallel_indicators": "yes"}, {"max_workers": 0}, {"max_workers": 2.5},
                {"setup_memory_fraction": 0}, {"setup_memory_fraction": 1.5}):
        with pytest.raises(ValueError):
            setup_scheduler(bad)


def test_pooled_research_workers_default_to_one_setup_worker(monkeypatch) -> None:
    """The optimizer's process pools run backtests in parallel: setup uses one worker
    per run there unless the caller sets max_workers."""
    import numba
    from photontest_bootstrap import initialize_research_worker

    monkeypatch.setenv(ss.POOLED_WORKER_ENV, "")  # restored after the initializer sets it
    monkeypatch.setattr(numba, "set_num_threads", lambda count: None)
    monkeypatch.setattr(ss, "physical_cores", lambda: 12)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONHASHSEED"):
        monkeypatch.setenv(name, "1")  # restored by monkeypatch after the initializer
    assert setup_scheduler({}).workers == 4
    initialize_research_worker()
    assert setup_scheduler({}).workers == 1
    assert setup_scheduler({"max_workers": 7}).workers == 7


def test_engine_options_accept_and_validate_the_settings() -> None:
    from photontest.engine.options import validate_photon_options

    opts = validate_photon_options({"parallel_indicators": True, "max_workers": 2, "setup_memory_fraction": 0.5})
    assert (opts["parallel_indicators"], opts["max_workers"], opts["setup_memory_fraction"]) == (True, 2, 0.5)
    with pytest.raises(ValueError, match="max_workers"):
        validate_photon_options({"max_workers": -1})


def test_schema_defaults() -> None:
    from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA

    assert ENGINE_OPTIONS_SCHEMA["parallel_indicators"].default is True
    assert ENGINE_OPTIONS_SCHEMA["max_workers"].default is None
    assert ENGINE_OPTIONS_SCHEMA["setup_memory_fraction"].default == 0.5
    assert "up to 4 physical cores" in ENGINE_OPTIONS_SCHEMA["max_workers"].description
    assert "parallel_backend" not in ENGINE_OPTIONS_SCHEMA


def test_setup_settings_do_not_change_the_run_identity() -> None:
    from photontest.app_services.services.run_resolution import _NON_SEMANTIC_OPTION_KEYS

    assert {"parallel_indicators", "max_workers", "setup_memory_fraction"} <= _NON_SEMANTIC_OPTION_KEYS
    assert "parallel_backend" not in _NON_SEMANTIC_OPTION_KEYS


def test_matrix_bytes() -> None:
    assert ss.matrix_bytes((10, 3)) == 240
    assert ss.matrix_bytes((10, 3), np.float32, 2) == 240


def test_tasks_handle_floating_point_errors_as_the_caller_does() -> None:
    with use_scheduler(SetupScheduler(3)) as scheduler:
        with np.errstate(divide="raise"):
            with pytest.raises(FloatingPointError):
                scheduler.run([SetupTask(lambda: np.divide(np.ones(3), np.zeros(3))) for _ in range(3)])
        with np.errstate(divide="ignore", invalid="raise"):
            caller = np.geterr()
            assert scheduler.run([SetupTask(np.geterr) for _ in range(3)]) == [caller] * 3


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("policy", ["call", "log"])
def test_tasks_inherit_error_callback_and_restore_worker_state(workers, policy):
    calls = []
    lock = threading.Lock()

    def callback(message, flag):
        with lock:
            calls.append((message, flag))

    class Log:
        def write(self, message):
            with lock:
                calls.append(message)

    handler = callback if policy == "call" else Log()
    original_policy, original_callback = np.geterr(), np.geterrcall()

    def divide():
        assert np.geterrcall() is handler
        return np.divide(np.ones(3), np.zeros(3))

    with use_scheduler(SetupScheduler(workers)) as scheduler:
        with np.errstate(divide=policy, call=handler):
            results = scheduler.run([SetupTask(divide) for _ in range(8)])
        assert len(calls) == 8
        assert all(np.isinf(result).all() for result in results)
        assert np.geterr() == original_policy
        assert np.geterrcall() is original_callback
        if workers > 1:
            # Inspect the reused pool directly, outside the scheduler's errstate wrapper.
            assert all(scheduler._pool.submit(np.geterrcall).result() is None for _ in range(8))
