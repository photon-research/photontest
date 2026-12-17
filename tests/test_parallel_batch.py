"""The serial optimizer path must not change the calling process environment."""
import functools

from photontest.research import optimizer


def _numeric_job(value: int) -> int:
    return value


def test_serial_batch_does_not_pin_calling_process(monkeypatch):
    def fail_if_called():
        raise AssertionError("serial batch must not pin the caller")

    monkeypatch.setattr(optimizer, "pin_numeric_environment", fail_if_called)
    assert optimizer.run_independent_batch(
        [functools.partial(_numeric_job, 3)], workers=1,
    ) == [3]


def test_pool_workers_split_the_cpus_for_rust(monkeypatch):
    import photontest_bootstrap as bootstrap

    monkeypatch.setattr(bootstrap.os, "sched_getaffinity", lambda _pid: set(range(16)), raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    bootstrap._share_rust_threads(4)
    assert bootstrap.os.environ["RAYON_NUM_THREADS"] == "4"
    bootstrap._share_rust_threads(32)
    assert bootstrap.os.environ["RAYON_NUM_THREADS"] == "1"
    monkeypatch.setenv("RAYON_NUM_THREADS", "2")  # a lower cap the user set stays
    bootstrap._share_rust_threads(4)
    assert bootstrap.os.environ["RAYON_NUM_THREADS"] == "2"


def test_default_workers_come_from_the_doctor_ceiling(monkeypatch):
    import photontest.doctor as doctor

    seen = []
    monkeypatch.setattr(doctor, "recommended_workers", lambda physical, available: seen.append(physical) or 1)
    assert optimizer.run_independent_batch([functools.partial(_numeric_job, 5)] * 2) == [5, 5]
    assert len(seen) == 1
