"""Regression coverage for PhotonDesk sweep lifecycle and result contracts."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.mark.asyncio
async def test_sweep_uses_session_dates(monkeypatch):
    """Sweeps must use the same effective config as a single run."""
    from photondesk.routes import sweeps

    session = SimpleNamespace(
        id="session-1",
        portfolio_config={
            "data_source": "config-source",
            "start_date": "2000-01-01",
            "end_date": "2001-01-01",
            "engine_options": {"commission": 0.0},
            "strategies": [{"period": 2}],
        },
        data_source="session-source",
        start_date="2020-01-01",
        end_date="2024-01-01",
        engine_options={"commission": 0.01},
    )
    sweep = SimpleNamespace(id="sweep-1")
    session_store = SimpleNamespace(get=Mock(return_value=session))
    service = SimpleNamespace(
        create_sweep=Mock(return_value=sweep), execute_sweep=AsyncMock(),
    )
    supervisor = SimpleNamespace(ensure_accepting=Mock(), create_task=Mock())
    monkeypatch.setattr(sweeps, "_get_session_store", lambda: session_store)
    monkeypatch.setattr(sweeps, "_get_sweep_service", lambda: service)
    monkeypatch.setattr(sweeps, "_get_task_supervisor", lambda: supervisor)

    from photondesk.models import SweepCreate

    await sweeps.create_sweep(
        "session-1",
        SweepCreate(sweep_spec={"params": [{"path": "strategies.0.period", "values": [2, 3]}]}),
    )

    expected = {
        **session.portfolio_config,
        "data_source": "session-source",
        "start_date": "2020-01-01",
        "end_date": "2024-01-01",
        "engine_options": {"commission": 0.01},
    }
    assert service.create_sweep.call_args.args[1] == expected
    coroutine = supervisor.create_task.call_args.args[0]
    assert service.execute_sweep.call_args.args[2] == expected
    coroutine.close()


def test_sweep_detail_with_null_metric_is_200(tmp_path, monkeypatch):
    import asyncio

    import httpx

    import photondesk.main as main
    from photondesk.db import get_connection, init_db
    from photondesk.models import SessionCreate
    from photondesk.services.run_store import RunStore
    from photondesk.services.session_store import SessionStore
    from photondesk.services.sweep_service import SweepService
    from photondesk.services.sweep_store import SweepStore

    init_db(tmp_path / "db.sqlite")
    conn = get_connection(tmp_path / "db.sqlite")
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    sweep_store = SweepStore(conn)
    session = session_store.create(SessionCreate(
        name="null metric",
        portfolio_config={"strategies": [{"period": 2}], "data_source": "demo_etf"},
    ))
    sweep = sweep_store.create(session.id, {
        "params": [{"path": "strategies.0.period", "values": [2, 3]}],
    }, 2)
    run = run_store.create_run(session.id, {
        "strategies": [{"period": 2}], "data_source": "demo_etf",
    }, "demo_etf", sweep_id=sweep.id)
    run_store.complete_run(
        run.id, metrics={"Sharpe": None}, equity_series={}, trades=[], duration_ms=1, logs=[],
    )
    service = SweepService(sweep_store, run_store, run_manager=object())
    monkeypatch.setattr(main, "_sweep_service", service)
    monkeypatch.setattr(main, "_sweep_store", sweep_store)

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test",
        ) as client:
            return await client.get(f"/api/sessions/{session.id}/sweeps/{sweep.id}")

    response = asyncio.run(request())
    conn.close()
    assert response.status_code == 200, response.text
    assert response.json()["runs"][0]["metrics"] == {"Sharpe": None}


def test_zero_step_rejected():
    from photondesk.models import SweepParam, SweepParamRange, SweepSpec
    from photondesk.services.sweep_service import expand_range, validate_sweep_spec

    spec = SweepSpec(params=[SweepParam(
        path="x", range=SweepParamRange(min=0, max=1, step=0),
    )])
    errors = validate_sweep_spec(spec, {"x": 1})
    assert any("step" in error.lower() for error in errors)
    with pytest.raises(ValueError, match="step"):
        expand_range(spec.params[0].range)


def test_tiny_range_is_bounded_before_expansion():
    from photondesk.models import SweepParamRange
    from photondesk.services.sweep_service import expand_range

    with pytest.raises(ValueError, match="50 values"):
        expand_range(SweepParamRange(min=0, max=1, step=1e-12))


def test_random_sweep_20_to_the_six_does_not_build_grid(monkeypatch):
    from photondesk.models import SweepParam, SweepSpec
    import photondesk.services.sweep_service as service

    params = [
        SweepParam(path=f"p{i}", values=list(range(20)))
        for i in range(6)
    ]
    spec = SweepSpec(params=params, search="random", max_runs=7, seed=41)
    monkeypatch.setattr(service, "_full_grid", lambda _params: (_ for _ in ()).throw(
        AssertionError("full grid was built")
    ))
    assert service.validate_sweep_spec(spec, {f"p{i}": 0 for i in range(6)}) == []
    combos = service.generate_combinations(spec)
    assert len(combos) == 7
    assert len({tuple(sorted(combo.items())) for combo in combos}) == 7


def test_dead_worker_marks_sweep_failed(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from photondesk.models import SweepSpec
    from photondesk.services import sweep_service as module

    class Store:
        def __init__(self):
            self.status = "pending"
            self.completed_runs = 0
            self.failed_runs = 0

        def start_running_cas(self, _sweep_id):
            self.status = "running"
            return self.status

        def update_status(self, _sweep_id, status):
            self.status = status

        def get(self, _sweep_id):
            return SimpleNamespace(status=self.status, failed_runs=0, completed_runs=0)

    class Runs:
        def cancel_pending_runs_for_sweep(self, _sweep_id):
            pass

    store = Store()
    service = module.SweepService(store, Runs(), object(), max_workers=1)
    spec = SweepSpec(params=[{"path": "x", "values": [1, 2]}])

    async def fail(*_args):
        raise RuntimeError("worker died")

    monkeypatch.setattr(service, "_execute_via_canonical_optimizer", fail)
    queue = module.subscribe_sweep("sweep-1")
    asyncio.run(service.execute_sweep("sweep-1", "session-1", {"x": 0}, spec))
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    module.unsubscribe_sweep("sweep-1", queue)
    assert store.status == "failed"
    assert events[-1]["type"] == "sweep_completed"
    assert events[-1]["status"] == "failed"


def test_startup_marks_running_sweep_interrupted(tmp_path):
    from photondesk.db import get_connection, init_db
    from photondesk.services.sweep_store import SweepStore
    from photondesk.services.session_store import SessionStore
    from photondesk.models import SessionCreate

    init_db(tmp_path / "db.sqlite")
    conn = get_connection(tmp_path / "db.sqlite")
    session = SessionStore(conn).create(SessionCreate(name="owner", portfolio_config={}))
    store = SweepStore(conn)
    sweep = store.create(session.id, {"params": []}, 2)
    store.update_status(sweep.id, "running")
    assert store.recover_interrupted_sweeps() == 1
    assert store.get(sweep.id).status == "interrupted"
    conn.close()


def test_all_failed_sweep_is_failed(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from photondesk.models import SweepSpec
    from photondesk.services.sweep_service import SweepService

    sweep = SimpleNamespace(status="running", failed_runs=2, completed_runs=0)
    class Store:
        def start_running_cas(self, _id): return "running"
        def get(self, _id): return sweep
        def update_status(self, _id, status): sweep.status = status
    service = SweepService(Store(), object(), object(), max_workers=1)
    async def no_combos(*_args): return False
    monkeypatch.setattr(service, "_execute_via_canonical_optimizer", no_combos)
    asyncio.run(service.execute_sweep(
        "sweep-1", "session-1", {"x": 1},
        SweepSpec(params=[{"path": "x", "values": [1, 2]}]),
    ))
    assert sweep.status == "failed"


def test_sweep_child_keeps_intraday_timing(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from photondesk.models import SweepSpec
    from photondesk.services import sweep_service as module

    captured = []

    class Store:
        def start_running_cas(self, _sweep_id):
            return "running"

        def get(self, _sweep_id):
            return SimpleNamespace(status="running", completed_runs=0, failed_runs=0)

        def increment_failed(self, _sweep_id):
            pass

    class Runs:
        def create_run(self, _session_id, config, _source, sweep_id=None):
            captured.append(config)
            return SimpleNamespace(id="child")

    service = module.SweepService(Store(), Runs(), object(), max_workers=1)
    monkeypatch.setattr(service, "_record_payload", Mock())
    spec = SweepSpec(params=[{"path": "strategies.0.period", "values": [2, 3]}])
    async def run_batch(*_args):
        return [{"status": "failed", "error": "unused"}]
    monkeypatch.setattr(module, "_run_canonical_batch_in_thread", run_batch)
    asyncio.run(service._execute_via_canonical_optimizer(
        "sweep-1", "session-1",
        {"strategies": [{"period": 2}], "start_date": "2024-01-01",
         "end_date": "2024-02-01", "data_source": "demo_etf",
         "engine_options": {"timeframe": "15m", "intraday": True}},
        spec, [{"strategies.0.period": 3}], 2, {"run_id": None, "val": None},
    ))
    assert captured == [{
        "strategies": [{"period": 3}], "start_date": "2024-01-01",
        "end_date": "2024-02-01", "data_source": "demo_etf",
        "engine_options": {"timeframe": "15m", "intraday": True},
    }]


def test_sweep_worker_equity_series_matches_single_run_builder(monkeypatch):
    from types import SimpleNamespace

    from photondesk.services import run_manager, run_receipt, sweep_worker

    result_model = SimpleNamespace(
        portfolio_metrics={"Sharpe": 1.0},
        equity_dates=["2024-01-02"],
        equity_curves={"Portfolio": [100_000]},
        drawdowns={"Portfolio": [0.0]},
        exposure={"Portfolio": [1.0]},
        temporal_contract={"timeframe": "15m", "is_intraday": True},
        session_labels=["2024-01-02"],
        trades=[],
    )
    spec = SimpleNamespace(
        start_date="2024-01-01", end_date="2024-01-31",
        initial_capital=100_000, engine_options={}, data_provenance={"provider": "demo"},
    )
    adapter = SimpleNamespace(run_full_backtest=lambda *_args: result_model)
    monkeypatch.setattr(sweep_worker, "_build_spec", lambda *_args: (spec, []))
    monkeypatch.setattr(run_manager, "_import_adapter", lambda: adapter)
    monkeypatch.setattr(run_receipt, "build_run_receipt", lambda *_args, **_kwargs: {"run_id": "run-1"})

    payload = sweep_worker.run_combo("run-1", {"strategies": []})
    expected = run_manager._equity_series_from_result_model(result_model)
    assert payload["equity_series"] == expected
    assert payload["equity_series"]["session_labels"] == ["2024-01-02"]
    assert payload["equity_series"]["timeframe"] == "15m"


def test_best_sweep_metrics_not_oos(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from photondesk.models import SweepSpec
    from photondesk.services.sweep_service import SweepService

    sweep = SimpleNamespace(
        id="sweep-1", session_id="session-1", status="running",
        failed_runs=0, completed_runs=2, total_runs=2,
    )
    class Sweeps:
        def start_running_cas(self, _id): return "running"
        def get(self, _id): return sweep
        def set_best_run(self, _id, run_id): sweep.best_run_id = run_id
        def update_status(self, _id, status): sweep.status = status
    run = SimpleNamespace(id="best", status="completed", run_number=1, metrics={"Sharpe": 1.4})
    class Runs:
        def list_runs_for_sweep(self, _id): return [run]
    experiment = SimpleNamespace(
        trial_reference=Mock(return_value={"trial_id": "trial-1", "data_sha256": "d", "code_sha256": "c"}),
        record_workflow=Mock(),
    )
    service = SweepService(Sweeps(), Runs(), object(), max_workers=1, experiment_store=experiment)

    async def execute(*_args):
        _args[-1]["run_id"] = "best"
        return False
    monkeypatch.setattr(service, "_execute_via_canonical_optimizer", execute)
    spec = SweepSpec(params=[{"path": "x", "values": [1, 2]}])
    asyncio.run(service.execute_sweep(
        "sweep-1", "session-1", {"strategies": []}, spec,
    ))
    kwargs = experiment.record_workflow.call_args.kwargs
    assert kwargs["full_metrics"] == {"Sharpe": 1.4}
    assert "oos_metrics" not in kwargs


def test_ws_sends_terminal_event_on_late_connect(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from photondesk.routes import ws

    sent = []
    websocket = SimpleNamespace(accept=AsyncMock(), send_json=AsyncMock(side_effect=lambda e: sent.append(e)))
    monkeypatch.setattr(ws, "_get_sweep_store", lambda: SimpleNamespace(
        get=lambda _sweep_id: SimpleNamespace(
            status="completed", completed_runs=2, total_runs=2, best_run_id="run-1",
        ),
    ), raising=False)
    asyncio.run(ws.ws_sweep_progress(websocket, "sweep-1"))
    assert sent and sent[0]["type"] == "sweep_completed"


@pytest.mark.parametrize(
    "status,event_type",
    [
        ("completed", "optimization_completed"),
        ("failed", "optimization_failed"),
        ("cancelled", "optimization_cancelled"),
        ("interrupted", "optimization_failed"),
    ],
)
def test_optimize_ws_sends_terminal_event_on_late_connect(monkeypatch, status, event_type):
    import asyncio
    from unittest.mock import AsyncMock

    from photondesk.routes import ws

    sent = []
    websocket = SimpleNamespace(
        accept=AsyncMock(), send_json=AsyncMock(side_effect=lambda event: sent.append(event)),
    )
    monkeypatch.setattr(ws, "_get_optimization_store", lambda: SimpleNamespace(
        get=lambda _opt_id: SimpleNamespace(
            status=status, best_run_id="best", error_message="worker failed",
        ),
    ))
    asyncio.run(ws.ws_optimize_progress(websocket, "opt-1"))
    assert sent[0]["type"] == event_type
    assert sent[0]["optimization_id"] == "opt-1"
    if status == "interrupted":
        assert sent[0]["type"] != "optimization_completed"


def test_cancel_does_not_erase_interrupted_optimization(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from photondesk.routes import optimize

    store = SimpleNamespace(
        get=lambda _opt_id: SimpleNamespace(id="opt-1", session_id="session-1", status="interrupted"),
        update_status=Mock(),
    )
    monkeypatch.setattr(optimize, "_get_optimization_store", lambda: store)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(optimize.cancel_optimization("session-1", "opt-1"))
    assert exc.value.status_code == 409
    store.update_status.assert_not_called()


def test_shutdown_interruption_survives_late_worker_return(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from photondesk.db import get_connection, init_db
    from photondesk.models import OptimizeSpec
    from photondesk.services.optimization_store import OptimizationStore
    from photondesk.services.optimizer_service import OptimizationService
    from photondesk.services.session_store import SessionStore
    from photondesk.models import SessionCreate

    init_db(tmp_path / "opt.sqlite")
    conn = get_connection(tmp_path / "opt.sqlite")
    session = SessionStore(conn).create(SessionCreate(name="owner", portfolio_config={}))
    store = OptimizationStore(conn)
    opt = store.create(session.id, {"method": "grid"}, total_trials=2)
    store.start_running_cas(opt.id)
    service = OptimizationService(store, object(), object(), max_workers=1)

    def late_worker(*_args):
        store.update_status(opt.id, "interrupted")
        return SimpleNamespace(cancelled=True, trials=[], best=None)

    monkeypatch.setattr(service, "_run_core", late_worker)
    asyncio.run(service.execute(
        opt.id, opt.session_id, {"strategies": []},
        OptimizeSpec(params=[{"path": "strategy.s1.period", "values": [2, 3]}]),
    ))
    assert store.get(opt.id).status == "interrupted"
    conn.close()


def test_interrupted_pending_optimization_does_not_start(tmp_path, monkeypatch):
    import asyncio

    from photondesk.db import get_connection, init_db
    from photondesk.models import OptimizeSpec
    from photondesk.services.optimization_store import OptimizationStore
    from photondesk.services.optimizer_service import OptimizationService
    from photondesk.services.session_store import SessionStore
    from photondesk.models import SessionCreate

    init_db(tmp_path / "pending.sqlite")
    conn = get_connection(tmp_path / "pending.sqlite")
    session = SessionStore(conn).create(SessionCreate(name="owner", portfolio_config={}))
    store = OptimizationStore(conn)
    opt = store.create(session.id, {"method": "grid"}, total_trials=2)
    store.update_status(opt.id, "interrupted")
    service = OptimizationService(store, object(), object())
    monkeypatch.setattr(service, "_run_core", lambda *_args: pytest.fail("interrupted work started"))
    asyncio.run(service.execute(
        opt.id, opt.session_id, {"strategies": []},
        OptimizeSpec(params=[{"path": "strategy.s1.period", "values": [2, 3]}]),
    ))
    assert store.get(opt.id).status == "interrupted"
    conn.close()
