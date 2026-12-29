"""RTS engine selection travels through API, MCP, worker and CLI request shapes."""

import importlib

import pytest


def test_desk_rts_request_models_accept_engine_options():
    from photondesk.models import RunStart
    from photondesk.routes.rts_agent import AgentRtsRun
    from photondesk.routes.script_sweeps import ScriptJob

    options = {"core": "rust"}
    assert RunStart(kind="rts_test", engine_options=options).engine_options == options
    assert ScriptJob(engine_options=options).engine_options == options
    assert AgentRtsRun(source_text="Settings:", engine_options=options).engine_options == options


def test_mcp_rts_tools_expose_engine_options():
    from photontest_mcp.server import TOOL_DEFINITIONS
    from photontest_mcp.variant_tools import DEFINITIONS

    run = next(tool for tool in TOOL_DEFINITIONS if tool["name"] == "run_rts_script")
    assert run["parameters"]["properties"]["engine_options"]["type"] == "object"
    for name in ("sweep_script", "alone_runs"):
        tool = next(item for item in DEFINITIONS if item["name"] == name)
        assert tool["parameters"]["properties"]["engine_options"]["type"] == "object"


def test_rts_cli_passes_selected_core(monkeypatch, capsys):
    from types import SimpleNamespace
    import photontest.realtest_execution as execution
    from photontest.cli import _rts_workflow_main

    seen = {}
    def run_rts(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(mode="test", artifact_paths={}, tables={}, data_used=None,
                               results=[], optimization=None, spy=None)
    monkeypatch.setattr(execution, "run_rts", run_rts)
    assert _rts_workflow_main("test", ["script.rts", "--core", "rust"]) == 0
    assert seen["engine_options"] == {"core": "rust"}
    assert "-test status: completed" in capsys.readouterr().out


def test_worker_rts_request_forwards_engine_options(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import photontest.realtest_execution as execution
    import photontest.app_services.worker.worker_main as worker

    artifact = tmp_path / "run"
    artifact.mkdir()
    (artifact / "output").mkdir()
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"kind": "rts_test", "origin_path": "sample.rts",
                                "source_text": "Settings:", "engine_options": {"core": "rust"}}))
    seen = {}
    monkeypatch.setattr(execution, "run_rts", lambda *a, **kw: (seen.update(kw) or
        execution.RTSRunResult(mode='test', results=[], tables={}, data_used={}, artifact_paths={})))
    monkeypatch.setattr(worker, "_rts_result_model", lambda *args: SimpleNamespace(
        after_tax=None, currency=None, to_json=lambda: "{}"))
    monkeypatch.setattr(worker, "emit", lambda *_: None)
    worker.run_rts_workload(str(spec), str(artifact))
    assert seen["engine_options"] == {"core": "rust"}
    assert json.loads((artifact / "rts.json").read_text())["engine_options"] == {"core": "rust"}


def test_desk_engine_options_schema_uses_existing_core_option():
    from photondesk.routes.engine_options import get_engine_options_schema

    core = next(option for option in get_engine_options_schema()["options"] if option["key"] == "core")
    assert core["control"] == "select"
    assert core["options"] == ["python", "rust", "rust_only"]


def test_worker_optimize_exposes_core_metadata(tmp_path, monkeypatch):
    import json
    import photontest.realtest_execution as execution
    import photontest.app_services.worker.worker_main as worker

    artifact = tmp_path / 'run'
    artifact.mkdir()
    request = tmp_path / 'request.json'
    request.write_text(json.dumps({'kind': 'rts_optimize', 'origin_path': 'case.rts',
                                  'source_text': '', 'engine_options': {'core': 'rust'}}))
    result = execution.RTSRunResult(mode='optimize', results=[], tables={}, artifact_paths={},
        core_path='python', core_fallback={'requested': 'rust', 'reason': 'sample fallback reason'})
    monkeypatch.setattr(execution, 'run_rts', lambda *a, **kw: result)
    monkeypatch.setattr(worker, 'emit', lambda *_: None)
    worker.run_rts_workload(str(request), str(artifact))
    payload = json.loads((artifact / 'rts.json').read_text())
    assert payload['core_path'] == 'python'
    assert payload['core_fallback']['reason'] == 'sample fallback reason'


async def test_alone_does_not_reuse_portfolio_with_different_engine_options(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    from photondesk.routes import script_sweeps, sweeps, runs
    from photondesk.routes.script_sweeps import AloneCreate

    path = tmp_path / "script.rts"
    plan = {"resolved_source_sha256": "source", "jobs": [{"execution_text": "text"}]}
    monkeypatch.setattr(script_sweeps, "_session", lambda _sid: (SimpleNamespace(source_text="text"), path))
    monkeypatch.setattr("photontest.rts_variants.prepare_alone", lambda *a, **kw: dict(plan))

    saved_run = SimpleNamespace(id="old", session_id="session", status="completed", trades=[],
                                equity_series=None)
    payload = {"rts": {"resolved_source_sha256": "source", "refused_entries": [],
                       "data_used": {"source": "bars.csv"}, "engine_options": {"core": "python"}}}
    class Store:
        _conn = SimpleNamespace(execute=lambda *a: SimpleNamespace(
            fetchone=lambda: {"result_data": json.dumps(payload)}))
        def get(self, _run_id): return saved_run
        def get_source(self, _run_id): return {"source_text": "text"}

    monkeypatch.setattr(runs, "_get_run_store", Store)
    class Supervisor:
        def ensure_accepting(self): pass
        def create_task(self, coro, **_kwargs): coro.close()
    monkeypatch.setattr(sweeps, "_get_task_supervisor", Supervisor)
    class Service:
        def create(self, _sid, received_plan, _body):
            assert "portfolio" not in received_plan
            return SimpleNamespace(id="sweep", status="pending")
        async def execute(self, *_args): pass
    monkeypatch.setattr(script_sweeps, "_service", Service)
    monkeypatch.setattr("photontest.rts_variants.reusable_data_used",
                        lambda *a, **kw: pytest.fail("must not validate/reuse data across engines"))

    result = await script_sweeps._start("session", AloneCreate(portfolio_run_id="old",
                                         engine_options={"core": "rust"}), "alone")
    assert result.id == "sweep"


async def test_script_sweep_route_forwards_engine_options_into_plan(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from photondesk.routes import script_sweeps, sweeps
    from photondesk.routes.script_sweeps import ScriptSweepCreate

    path = tmp_path / "script.rts"
    monkeypatch.setattr(script_sweeps, "_session", lambda _sid: (SimpleNamespace(source_text="text"), path))
    seen = {}
    plan = {"kind": "script", "jobs": []}
    def prepare_sweep(*args, **kwargs):
        seen["prepare"] = kwargs
        return plan
    monkeypatch.setattr("photontest.rts_variants.prepare_sweep", prepare_sweep)
    class Supervisor:
        def ensure_accepting(self): pass
        def create_task(self, coro, **_kwargs): coro.close()
    monkeypatch.setattr(sweeps, "_get_task_supervisor", Supervisor)
    class Service:
        def create(self, _sid, received_plan, request):
            seen["plan"] = received_plan
            seen["request"] = request
            return SimpleNamespace(id="sweep", status="pending")
        async def execute(self, *_args): pass
    monkeypatch.setattr(script_sweeps, "_service", Service)

    options = {"core": "rust"}
    result = await script_sweeps._start("session", ScriptSweepCreate(engine_options=options), "script")
    assert result.id == "sweep"
    assert seen["prepare"]["engine_options"] == options
    assert seen["plan"] is plan
    assert seen["request"]["engine_options"] == options


async def test_script_sweep_persists_actual_core_metadata(monkeypatch):
    from types import SimpleNamespace
    import photondesk.services.script_sweeps as service_module

    persisted = {}
    class RunStore:
        def create_run(self, *_args, **_kwargs):
            return SimpleNamespace(id="run")
        def fail_run(self, *_args, **_kwargs): pytest.fail("unexpected failure")
        def list_runs_for_sweep(self, *_args): return []
    class SweepStore:
        _conn = SimpleNamespace(execute=lambda *_args: None, commit=lambda: None)
        def start_running_cas(self, _sweep_id): return "running"
        def get(self, _sweep_id): return SimpleNamespace(status="running", failed_runs=0, completed_runs=0,
                                                         sweep_spec={})
        def increment_completed(self, _sweep_id): pass
        def increment_failed(self, _sweep_id): pass
        def set_best_run(self, *_args): pass
        def update_status(self, *_args): pass
    class RunManager:
        def _persist_result_model(self, _run_id, _config, _target, _model, _logs, _started, _warnings, *, rts):
            persisted.update(rts)
        def _check_result_budget(self, _result): pass
    class ResultModel:
        @staticmethod
        def from_dict(_raw): return SimpleNamespace(run_id=None, currency={"account": "EUR", "symbols": {}, "sources": []})

    def execute_plan(plan, *, on_result, cancelled):
        job = plan["jobs"][0]
        on_result({"variant_id": job["variant_id"], "status": "completed", "result_model": {},
                   "duration_ms": 1, "data_used": {"source": "bars.csv"},
                   "resolved_source_sha256": "sha", "metrics": {"Sharpe": 1.0},
                   "core_path": "rust", "core_fallback": None})
        return {"variants": []}
    monkeypatch.setattr("photontest.rts_variants.execute_plan", execute_plan)
    monkeypatch.setattr(service_module, "_publish_sweep_event", lambda *_args: None)
    monkeypatch.setattr(importlib.import_module("photontest.app_services.domain.models"), "ResultModel", ResultModel)

    plan = {"jobs": [{"variant_id": "1", "execution_text": "text", "engine_options": {"core": "rust"}}]}
    service = service_module.ScriptSweepService(SweepStore(), RunStore(), RunManager())
    await service.execute("sweep", "session", plan)
    assert persisted["engine_options"] == {"core": "rust"}
    assert persisted["core_path"] == "rust"
    assert persisted["core_fallback"] is None
    assert persisted["currency"] == "EUR"  # as a Test has it: the benchmark beside the run counts in it

