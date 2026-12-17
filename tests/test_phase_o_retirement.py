from __future__ import annotations

import sys
from pathlib import Path

import pytest


# photondesk/backend contains its OWN top-level `tests` package, so a module-scope
# sys.path.insert here poisons import resolution for the whole pytest session and every
# spawned worker - the exact G-6 order-dependence class SUITE_FAILURE_BASELINE documents.
# The path is prepended only for the duration of each test that needs SweepService
# (monkeypatch restores it), which also keeps spawn-based pools working inside the test.
@pytest.fixture
def sweep_service_cls(monkeypatch):
    backend = Path(__file__).resolve().parents[1] / "photondesk" / "backend"
    monkeypatch.syspath_prepend(str(backend))
    # In a full-suite session the repo-root photondesk/ directory (no __init__.py) may
    # already be cached as a NAMESPACE package - its __path__ has no services/, so the
    # real backend package can never be found through it. Evict any cached photondesk*
    # modules for the duration of this test; monkeypatch restores the originals.
    for name in sorted(k for k in sys.modules if k == "photondesk" or k.startswith("photondesk.")):
        monkeypatch.delitem(sys.modules, name, raising=False)
    from photondesk.services.sweep_service import SweepService

    yield SweepService
    # Drop the backend modules this test imported so later tests see the pristine
    # namespace-package view again (monkeypatch only restores what existed before).
    for name in sorted(k for k in sys.modules if k == "photondesk" or k.startswith("photondesk.")):
        sys.modules.pop(name, None)


def test_photondesk_sweep_service_is_supported_at_construction(sweep_service_cls) -> None:
    service = sweep_service_cls(None, None, None)
    assert service._sweep_store is None
    assert service._run_store is None
    assert service._run_manager is None
    assert service._max_workers is None


@pytest.mark.asyncio
async def test_sweep_service_delegates_and_has_no_retired_executor_methods(monkeypatch, sweep_service_cls) -> None:
    from types import SimpleNamespace
    import photondesk.services.sweep_service as sweep_module
    from photondesk.models import SweepParam, SweepSpec

    class FakeRunStore:
        def __init__(self):
            self.rows = []

        def create_run(self, session_id, config, data_source, sweep_id=None):
            row = SimpleNamespace(id=f"run-{len(self.rows)}")
            self.rows.append(row)
            return row

    service = sweep_service_cls.__new__(sweep_service_cls)
    service._run_store = FakeRunStore()
    service._is_cancelled = lambda _sweep_id: False
    recorded = []
    service._record_payload = lambda *args: recorded.append(args)
    calls = []

    def fake_dispatch(jobs, workers):
        calls.append((len(jobs), workers))
        return [{"status": "completed", "metrics": {"Sharpe": 1.0}} for _ in jobs]

    monkeypatch.setattr(sweep_module, "_run_jobs_via_canonical_optimizer", fake_dispatch)
    monkeypatch.setattr(sweep_module, "run_combo", lambda run_id, config: {})
    spec = SweepSpec(params=[SweepParam(path="engine_options.x", values=[1, 2])])
    await service._execute_via_canonical_optimizer(
        "sweep", "session", {"engine_options": {}}, spec,
        [{"engine_options.x": 1}, {"engine_options.x": 2}], 2, {"run_id": None, "val": None},
    )
    assert calls == [(2, 2)]
    assert len(recorded) == 2
    assert not hasattr(service, "_execute_serial")
    assert not hasattr(service, "_execute_parallel")
