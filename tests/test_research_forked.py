"""map_forked runs jobs in forked workers on data loaded once, in order, and refuses after a Rust-core run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust import spec
from photontest.research import forked


def test_jobs_run_in_forked_workers_in_order_and_see_the_parent_data(monkeypatch):
    monkeypatch.setattr(spec, "_CORE_CALLED", False)
    data = pd.DataFrame({"x": np.arange(1000.)})  # loaded once in the parent, read by every worker

    def work(k):
        import os
        return k, float(data["x"].sum()) + k, os.getpid()

    out = forked.map_forked(work, range(6), workers=3)
    assert [row[:2] for row in out] == [(k, 499500.0 + k) for k in range(6)]
    import os
    assert all(pid != os.getpid() for _, _, pid in out)
    assert forked.map_forked(work, [1], workers=3)[0][2] == os.getpid()  # one job runs here


def test_refuses_to_fork_after_the_rust_core_ran(monkeypatch):
    monkeypatch.setattr(spec, "_CORE_CALLED", True)
    with pytest.raises(RuntimeError, match="before any Rust-core backtest"):
        forked.map_forked(lambda k: k, range(3), workers=2)


@pytest.mark.parametrize("death", ["kill", "abort"])
def test_a_worker_that_dies_without_a_reply_fails_the_run_naming_its_job(monkeypatch, death):
    # A crash in native code (a Rust out-of-bounds read, a segfault, an OOM kill) ends the worker with no reply;
    # the run must stop with an error, not wait forever for the lost job (11-25: a 12-hour hang).
    import os
    import signal

    monkeypatch.setattr(spec, "_CORE_CALLED", False)

    def work(k):
        if k == 2:
            if death == "kill":
                os.kill(os.getpid(), signal.SIGKILL)
            os.abort()
        return k

    def give_up(*_):
        raise TimeoutError("map_forked hung on a dead worker")

    old = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(60)
    try:
        with pytest.raises(RuntimeError, match=r"job [0-2] .*worker process died"):
            forked.map_forked(work, range(5), workers=2)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_a_job_exception_still_reaches_the_caller(monkeypatch):
    monkeypatch.setattr(spec, "_CORE_CALLED", False)

    def work(k):
        if k == 1:
            raise ValueError("bad variant 1")
        return k

    with pytest.raises(ValueError, match="bad variant 1"):
        forked.map_forked(work, range(4), workers=2)
