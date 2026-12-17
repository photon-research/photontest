"""Tests for the optimizer API endpoints (Task 3).

These exercise the real route + background-task dispatch + store persistence path WITHOUT the
photontest research core installed (the backend venv intentionally ships without it — see
photondesk/CLAUDE.md). The heavy core touchpoints on ``optimizer_service`` are faked so
``OptimizationService.execute`` runs fully in-process:

- ``_run_core`` is replaced with a canned ``OptimizeResult``-shaped object (plain namespaces) so no
  adapter / SharedDataCache / engine is needed;
- the Â§5.1 reporting helpers (``is_oos_metrics`` / ``_jsonable``) are injected as a fake
  ``photontest.research.reporting`` module so ``_trial_summary_for`` resolves its IS/OOS grouping;
- the overfitting gate + serializer are stubbed to a fixed robust verdict and the durable trial
  registry is disabled (honest cross-session N is covered by the service unit tests).
"""

import asyncio
import sys
import time
import threading
from types import ModuleType, SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient


def _module_present(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _import_photondesk_with_stubs():
    """Import the ``photondesk`` modules these tests need, stubbing optional deps ONLY for the
    duration of the import, then restoring ``sys.modules`` so no other test file is polluted.

    ``photondesk.main`` transitively does module-level ``import numpy as np`` (``monte_carlo`` /
    ``walk_forward``) and ``from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE``
    (``run_manager`` / ``walk_forward``). In the lean backend venv neither dep is present; both are
    import-only here (the optimizer core is faked below, the engine is never driven), so bare module
    stubs suffice. We register exactly the keys we add and pop them again after import — leaving the
    session's ``sys.modules`` untouched so e.g. ``test_monte_carlo`` / ``test_optimizer_service`` still
    see numpy as genuinely absent and skip/error exactly as they do standalone. A fully provisioned
    venv installs nothing (the real packages are found and used)."""
    added: list[str] = []

    def _ensure(name: str, factory) -> None:
        if not _module_present(name) and name not in sys.modules:
            sys.modules[name] = factory()
            added.append(name)

    _ensure("numpy", lambda: ModuleType("numpy"))
    if not _module_present("photontest.app_services.services.engine_options_schema"):
        root = sys.modules.get("photontest") or ModuleType("photontest")
        root.__path__ = []
        app_services = sys.modules.get("photontest.app_services") or ModuleType("photontest.app_services")
        app_services.__path__ = []
        services = sys.modules.get("photontest.app_services.services") or ModuleType("photontest.app_services.services")
        services.__path__ = []
        schema = ModuleType("photontest.app_services.services.engine_options_schema")
        schema.DEFAULT_ENGINE = "advanced_fast"
        root.app_services = app_services
        app_services.services = services
        services.engine_options_schema = schema
        for name, mod in (
            ("photontest", root),
            ("photontest.app_services", app_services),
            ("photontest.app_services.services", services),
            ("photontest.app_services.services.engine_options_schema", schema),
        ):
            if name not in sys.modules:
                sys.modules[name] = mod
                added.append(name)

    try:
        import photondesk.main as main_module
        import photondesk.services.optimizer_service as opt_svc
        from photondesk.db import get_connection, init_db
        from photondesk.models import SessionCreate
        from photondesk.services.optimization_store import OptimizationStore
        from photondesk.services.optimizer_service import OptimizationService
        from photondesk.services.run_manager import RunManager
        from photondesk.services.run_store import RunStore
        from photondesk.services.session_store import SessionStore
    finally:
        # Drop ONLY the stub modules we registered so the rest of the session is unaffected. The
        # already-imported photondesk modules keep their bound ``np`` reference (harmless: their numpy
        # code paths are never exercised by these route tests).
        for name in added:
            sys.modules.pop(name, None)

    return SimpleNamespace(
        main_module=main_module, opt_svc=opt_svc, app=main_module.app,
        get_connection=get_connection, init_db=init_db, SessionCreate=SessionCreate,
        OptimizationStore=OptimizationStore, OptimizationService=OptimizationService,
        RunManager=RunManager, RunStore=RunStore, SessionStore=SessionStore,
    )


_pd = _import_photondesk_with_stubs()
main_module = _pd.main_module
opt_svc = _pd.opt_svc
app = _pd.app
get_connection = _pd.get_connection
init_db = _pd.init_db
SessionCreate = _pd.SessionCreate
OptimizationStore = _pd.OptimizationStore
OptimizationService = _pd.OptimizationService
RunManager = _pd.RunManager
RunStore = _pd.RunStore
SessionStore = _pd.SessionStore


PORTFOLIO_CONFIG = {
    "name": "TestPortfolio",
    "strategies": [{
        "name": "RSI2",
        "side": "long",
        "entry_setup": "RSI(2) < 15",
        "exit_rule": "RSI(2) > 50",
        "max_positions": 5,
        "qty_type": "percent",
        "quantity": 0.2,
    }],
    "initial_capital": 100000,
    "data_source": "demo_etf",
    "start_date": "2020-01-01",
    "end_date": "2024-01-01",
    "engine_options": {"commission": 0.001},
}


# --------------------------------------------------------------------------- fake core


def _fake_reporting_module() -> ModuleType:
    """A stand-in ``photontest.research.reporting`` carrying the two Â§5.1 helpers the service uses."""
    mod = ModuleType("photontest.research.reporting")

    def _jsonable(v):
        if v is None or isinstance(v, (bool, int, str)):
            return v
        try:
            return float(v)
        except (TypeError, ValueError):
            return str(v)

    def is_oos_metrics(is_result, oos_result) -> dict:
        is_result = is_result or {}
        oos_result = oos_result or {}
        keys = list(is_result.keys()) + [k for k in oos_result if k not in is_result]
        return {
            m: {"is": _jsonable(is_result.get(m)), "oos": _jsonable(oos_result.get(m))}
            for m in keys
        }

    def sample_metrics(full_result=None, is_result=None, oos_result=None) -> dict:
        full_result = full_result or {}
        is_result = is_result or {}
        oos_result = oos_result or {}
        keys = list(full_result)
        keys += [k for k in is_result if k not in full_result]
        keys += [k for k in oos_result if k not in full_result and k not in is_result]
        return {
            m: {
                "full": _jsonable(full_result.get(m)),
                "is": _jsonable(is_result.get(m)),
                "oos": _jsonable(oos_result.get(m)),
            }
            for m in keys
        }

    mod._jsonable = _jsonable
    mod.is_oos_metrics = is_oos_metrics
    mod.sample_metrics = sample_metrics
    return mod


def _fake_result(n_trials: int):
    """An ``OptimizeResult``-shaped namespace with ``n_trials`` ok trials carrying paired IS/OOS
    metrics (suffixed keys, the way the engine emits them) so ``_trial_summary_for`` can split them."""
    trials = []
    for i in range(n_trials):
        trials.append(SimpleNamespace(
            trial_id=i,
            config={"engine.max_positions": (i + 1) * 5},
            objective=float(i),
            metrics={"sharpe_is": 1.0 + i * 0.1, "sharpe_oos": 0.8 + i * 0.1},
            status="ok",
            error=None,
        ))
    best = max(trials, key=lambda t: t.objective)
    return SimpleNamespace(best=best, trials=trials)


def _fake_types_module() -> ModuleType:
    """A stand-in ``photontest.research.types`` carrying ``parse_param_target`` so the pure
    ``build_param_space`` (called by ``service.create``) routes paths without the real core."""
    mod = ModuleType("photontest.research.types")

    def parse_param_target(path: str):
        kind = "strategy_var" if str(path).startswith("strategy.") else "engine_option"
        return SimpleNamespace(kind=kind, path=path, name=str(path).split(".")[-1])

    mod.parse_param_target = parse_param_target
    return mod


def _install_fake_core(monkeypatch, n_trials: int):
    """Patch every photontest touchpoint on ``optimizer_service`` so ``create`` + ``execute`` run
    core-free in the lean backend venv."""
    if not _module_present("photontest.research"):
        research = ModuleType("photontest.research")
        research.__path__ = []
        monkeypatch.setitem(sys.modules, "photontest.research", research)
        if "photontest" in sys.modules:
            monkeypatch.setattr(sys.modules["photontest"], "research", research, raising=False)
    # Inject the pure helpers under the canonical names used by the service.
    monkeypatch.setitem(sys.modules, "photontest.research.types", _fake_types_module())
    monkeypatch.setitem(sys.modules, "photontest.research.reporting", _fake_reporting_module())

    # Replace the engine-driving core call with a canned result (one trial per param value). The
    # ``should_cancel`` hook is accepted (the real signature threads it through) but ignored on the
    # fast path — the cancel-actually-stops behaviour is exercised by the slow-core test below.
    def _fake_run_core(
        self, base_config, param_space, param_targets, spec,
        should_cancel=None, on_trial_complete=None, opt_id=None, resume=False,
    ):
        result = _fake_result(n_trials)
        if on_trial_complete is not None:
            for trial in result.trials:
                on_trial_complete(trial)
        return result

    monkeypatch.setattr(OptimizationService, "_run_core", _fake_run_core, raising=True)

    # Stub the overfitting gate + serializer to a fixed robust verdict, and disable the durable
    # registry so honest-N lookup is skipped (covered by the service unit tests).
    fake_gate = SimpleNamespace(verdict="robust")
    monkeypatch.setattr(opt_svc, "overfitting_gate_result", lambda result, **kw: fake_gate)
    monkeypatch.setattr(
        opt_svc, "serialize_overfit_gate",
        lambda g: {"verdict": g.verdict, "dsr": 0.9, "pbo": 0.1},
    )
    monkeypatch.setattr(opt_svc, "_trial_registry", lambda *a, **k: None)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture()
def client_with_fake_core(tmp_path, monkeypatch):
    """Wired app stores on a fresh temp DB, the fake core installed, and a seeded session.

    Yields ``(client, session_id)`` matching the Task 3 test contract.
    """
    from photondesk.services.task_supervisor import TaskSupervisor

    main_module._task_supervisor = TaskSupervisor()
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    run_manager = RunManager(run_store)
    opt_store = OptimizationStore(get_connection(db_path))
    opt_service = OptimizationService(opt_store, run_store, run_manager, max_workers=1)
    from photondesk.services.walk_forward import WalkForwardService
    wf_service = WalkForwardService(get_connection(db_path))

    main_module._session_store = session_store
    main_module._run_store = run_store
    main_module._run_manager = run_manager
    main_module._optimization_store = opt_store
    main_module._optimization_service = opt_service
    main_module._walk_forward_service = wf_service

    _install_fake_core(monkeypatch, n_trials=3)

    session = session_store.create(SessionCreate(
        name="Test",
        portfolio_config=PORTFOLIO_CONFIG,
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2024-01-01",
    ))

    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://test")
    yield client, session.id

    conn.close()
    main_module._session_store = None
    main_module._run_store = None
    main_module._run_manager = None
    main_module._optimization_store = None
    main_module._optimization_service = None
    main_module._walk_forward_service = None


async def _poll_until_done(client, session_id, opt_id, timeout=5.0):
    """Poll the detail endpoint until the optimization reaches a terminal status (or timeout)."""
    deadline = asyncio.get_event_loop().time() + timeout
    detail = None
    while asyncio.get_event_loop().time() < deadline:
        r = await client.get(f"/api/sessions/{session_id}/optimizations/{opt_id}")
        assert r.status_code == 200, r.text
        detail = r.json()
        if detail["status"] in ("completed", "failed", "cancelled"):
            return detail
        await asyncio.sleep(0.02)
    raise AssertionError(f"optimization did not finish in time: {detail}")


# --------------------------------------------------------------------------- tests


@pytest.mark.asyncio
async def test_create_get_optimize(client_with_fake_core):
    client, session_id = client_with_fake_core
    body = {"spec": {"params": [{"path": "engine.max_positions", "values": [5, 10, 20]}],
                     "objective": "sharpe", "overfit_gate": True}}
    r = await client.post(f"/api/sessions/{session_id}/optimizations", json=body)
    assert r.status_code == 201, r.text
    opt_id = r.json()["id"]
    # background task runs the fake core; poll to completion
    detail = await _poll_until_done(client, session_id, opt_id)
    assert detail["status"] == "completed", detail
    assert detail["best_run_id"]
    assert detail["overfit"]["verdict"] in ("robust", "suspect", "overfit")
    assert len(detail["trial_summaries"]) == 3
    # Â§5.1 contract: every trial summary in the JSON exposes paired IS/OOS metrics grouped by metric
    m = detail["trial_summaries"][0]["metrics"]
    assert set(m["sharpe"]) == {"full", "is", "oos"}


@pytest.mark.asyncio
async def test_walk_forward_optimization_route_persists_wfo_row(client_with_fake_core, monkeypatch):
    """The /optimizations/walk-forward route runs the (here-faked) true-WFO service, persists an
    ``optimizations`` row with ``spec.method='wfo'`` and returns immediately while it runs."""
    from photondesk.services.walk_forward import WalkForwardService

    canned = {
        "n_windows": 2,
        "anchored": False,
        "windows": [
            {"window_number": 1, "status": "ok", "best_config": {"strategy.m.side": "long"},
             "is_objective": 1.0, "is_date_range": ["a", "b"], "oos_date_range": ["c", "d"],
             "oos_return": 0.1, "metrics": {"Sharpe": {"is": 1.0, "oos": 0.8}}, "wfe": 0.8},
            {"window_number": 2, "status": "ok", "best_config": {"strategy.m.side": "short"},
             "is_objective": 1.2, "is_date_range": ["e", "f"], "oos_date_range": ["g", "h"],
             "oos_return": 0.2, "metrics": {"Sharpe": {"is": 1.2, "oos": 0.9}}, "wfe": 0.75},
        ],
        "param_history": [{"strategy.m.side": "long"}, {"strategy.m.side": "short"}],
        "oos_equity": {"dates": ["c", "d", "g", "h"], "values": [100.0, 110.0, 110.0, 132.0]},
        "wfe_mean": 0.775,
    }

    def _fake_wfo(self, portfolio_config, param_space, **kwargs):
        # genuinely received the routed param space + objective off the request
        assert "strategy.m.side" in param_space
        assert kwargs["n_windows"] == 2 and kwargs["anchored"] is False
        return canned

    monkeypatch.setattr(WalkForwardService, "run_walk_forward_optimize_sync", _fake_wfo)

    client, session_id = client_with_fake_core
    body = {
        "params": [{"path": "strategy.m.side", "values": ["long", "short"]}],
        "objective": "sharpe", "n_windows": 2, "anchored": False,
    }
    r = await client.post(f"/api/sessions/{session_id}/optimizations/walk-forward", json=body)
    assert r.status_code == 201, r.text
    payload = r.json()
    assert payload["status"] in ("pending", "running")
    opt_id = payload["id"]

    # persisted as an optimizations row with spec.method='wfo' (NOT an analysis_job)
    detail = await _poll_until_done(client, session_id, opt_id)
    assert detail["spec"]["method"] == "wfo"
    assert detail["status"] == "completed", detail
    # the full payload is retrievable from the side optimization_results table
    assert main_module._optimization_store.get_result(opt_id)["wfe_mean"] == 0.775


@pytest.mark.asyncio
async def test_wfo_window_payload_reaches_optimization_detail(client_with_fake_core, monkeypatch):
    """P1.18: the per-window IS/OOS payload must travel ON ``OptimizationOut`` (the detail endpoint),
    not be write-only in the side ``optimization_results`` table. The OptimizeTab reads the windows
    off the optimization detail, so a completed true-WFO run's detail JSON carries a ``wfo`` block
    with the per-window winners + paired IS/OOS metrics + stitched OOS equity + ``wfe_mean``."""
    from photondesk.services.walk_forward import WalkForwardService

    canned = {
        "n_windows": 2,
        "anchored": False,
        "windows": [
            {"window_number": 1, "status": "ok", "best_config": {"strategy.m.side": "long"},
             "is_objective": 1.0, "is_date_range": ["2020-01-02", "2020-12-31"],
             "oos_date_range": ["2021-01-04", "2021-03-31"], "oos_return": 0.1,
             "metrics": {"Sharpe": {"is": 1.0, "oos": 0.8}}, "wfe": 0.8},
            {"window_number": 2, "status": "ok", "best_config": {"strategy.m.side": "short"},
             "is_objective": 1.2, "is_date_range": ["2021-04-01", "2021-06-30"],
             "oos_date_range": ["2021-07-01", "2021-09-30"], "oos_return": 0.2,
             "metrics": {"Sharpe": {"is": 1.2, "oos": 0.9}}, "wfe": 0.75},
        ],
        "param_history": [{"strategy.m.side": "long"}, {"strategy.m.side": "short"}],
        "oos_equity": {"dates": ["2021-01-04", "2021-09-30"], "values": [100.0, 132.0]},
        "wfe_mean": 0.775,
        "stability": {
            "parameter_drift": {
                "strategy.m.side": [
                    {"window_index": 1, "value": "long"},
                    {"window_index": 2, "value": "short"},
                ],
            },
            "winner_churn": {"changes": 1, "comparisons": 1, "rate": 1.0},
            "wfe_distribution": {
                "per_window": [
                    {"window_index": 1, "wfe": 0.8},
                    {"window_index": 2, "wfe": 0.75},
                ],
                "median": 0.775, "q1": 0.7625, "q3": 0.7875, "iqr": 0.025,
            },
            "window_status_counts": {"ok": 2},
        },
    }

    monkeypatch.setattr(
        WalkForwardService, "run_walk_forward_optimize_sync",
        lambda self, portfolio_config, param_space, **kwargs: canned,
    )

    client, session_id = client_with_fake_core
    body = {
        "params": [{"path": "strategy.m.side", "values": ["long", "short"]}],
        "objective": "sharpe", "n_windows": 2, "anchored": False,
    }
    r = await client.post(f"/api/sessions/{session_id}/optimizations/walk-forward", json=body)
    assert r.status_code == 201, r.text
    opt_id = r.json()["id"]

    detail = await _poll_until_done(client, session_id, opt_id)
    # The WFO payload is carried on the detail (NOT just in the side table).
    assert detail.get("wfo") is not None, "OptimizationOut must carry the WFO window payload"
    wfo = detail["wfo"]
    assert wfo["wfe_mean"] == 0.775
    assert len(wfo["windows"]) == 2
    w0 = wfo["windows"][0]
    # Per-window winner + paired IS/OOS metric block + WFE reach the client.
    assert w0["best_config"] == {"strategy.m.side": "long"}
    assert w0["metrics"]["Sharpe"] == {"is": 1.0, "oos": 0.8}
    assert w0["wfe"] == 0.8
    assert wfo["oos_equity"]["values"] == [100.0, 132.0]
    assert wfo["stability"]["winner_churn"]["rate"] == 1.0
    assert wfo["stability"]["parameter_drift"]["strategy.m.side"][1] == {
        "window_index": 2, "value": "short",
    }

    # A plain (non-WFO) optimization carries wfo=None (the side table has no payload for it).
    body2 = {"spec": {"params": [{"path": "engine.max_positions", "values": [5, 10]}]}}
    r2 = await client.post(f"/api/sessions/{session_id}/optimizations", json=body2)
    assert r2.status_code == 201, r2.text
    plain_id = r2.json()["id"]
    plain = await _poll_until_done(client, session_id, plain_id)
    assert plain.get("wfo") is None


@pytest.mark.asyncio
async def test_walk_forward_optimization_route_session_not_found(client_with_fake_core):
    client, _ = client_with_fake_core
    body = {"params": [{"path": "strategy.m.side", "values": ["long", "short"]}]}
    r = await client.post("/api/sessions/nope/optimizations/walk-forward", json=body)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_walk_forward_optimization_route_resumes_same_record(
    client_with_fake_core, monkeypatch
):
    from photondesk.services.walk_forward import WalkForwardService

    calls = []
    canned = {
        "n_windows": 2,
        "anchored": True,
        "windows": [
            {"window_number": 1, "status": "ok"},
            {"window_number": 2, "status": "ok"},
        ],
        "param_history": [{"strategy.m.side": "long"}] * 2,
        "oos_equity": {"dates": ["a", "b"], "values": [100.0, 101.0]},
        "wfe_mean": 0.5,
    }

    def _fake_wfo(self, portfolio_config, param_space, **kwargs):
        calls.append(kwargs)
        return canned

    monkeypatch.setattr(WalkForwardService, "run_walk_forward_optimize_sync", _fake_wfo)
    client, session_id = client_with_fake_core
    stored_spec = {
        "params": [{"path": "strategy.m.side", "values": ["long", "short"]}],
        "objective": "sharpe",
        "direction": "max",
        "method": "wfo",
        "search_method": "random",
        "n_windows": 2,
        "seed": 19,
        "error_policy": "skip",
    }
    opt = main_module._optimization_store.create(session_id, stored_spec, total_trials=2)
    main_module._optimization_store.update_status(opt.id, "failed")

    response = await client.post(
        f"/api/sessions/{session_id}/optimizations/{opt.id}/resume"
    )
    assert response.status_code == 202, response.text
    detail = await _poll_until_done(client, session_id, opt.id)

    assert detail["id"] == opt.id
    assert detail["status"] == "completed", detail
    assert calls[0]["resume"] is True
    assert calls[0]["method"] == "random"
    assert calls[0]["error_policy"] == "skip"


@pytest.mark.asyncio
async def test_list_optimizations(client_with_fake_core):
    client, session_id = client_with_fake_core
    body = {"spec": {"params": [{"path": "engine.max_positions", "values": [5, 10]}]}}
    await client.post(f"/api/sessions/{session_id}/optimizations", json=body)
    await client.post(f"/api/sessions/{session_id}/optimizations", json=body)
    r = await client.get(f"/api/sessions/{session_id}/optimizations")
    assert r.status_code == 200
    assert len(r.json()) == 2


@pytest.mark.asyncio
async def test_optimize_session_not_found(client_with_fake_core):
    client, _ = client_with_fake_core
    body = {"spec": {"params": [{"path": "engine.max_positions", "values": [5, 10]}]}}
    r = await client.post("/api/sessions/nonexistent/optimizations", json=body)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_get_optimize_not_found(client_with_fake_core):
    client, session_id = client_with_fake_core
    r = await client.get(f"/api/sessions/{session_id}/optimizations/nonexistent")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_cancel_optimize_actually_stops_and_stays_cancelled(
    client_with_fake_core, monkeypatch,
):
    """P1.11: cancel mid-run and assert cancellation ACTUALLY took effect (not "200 or 409"):

    - the core stops within a couple trials of the cancel point (NOT all N) — proven by a slow core
      that polls ``should_cancel`` and counts how many trials it ran (a fast fake that ignores the
      hook would run all N);
    - the terminal status is ``cancelled`` and is NOT overwritten back to ``completed`` by the
      background task finishing (CAS terminal status).

    ``execute`` is driven as a task we hold so the assertions run AFTER it fully finishes (no race);
    the cancel still goes through the REAL DELETE route, exercising the full DELETE â†’ flag â†’ core
    ``should_cancel`` â†’ CAS-terminal plumbing.
    """
    client, session_id = client_with_fake_core
    service = main_module._optimization_service
    TOTAL = 20
    ran = {"n": 0}
    ready_to_cancel = threading.Event()
    release_core = threading.Event()

    def _slow_run_core(
        self, base_config, param_space, param_targets, spec,
        should_cancel=None, on_trial_complete=None, opt_id=None, resume=False,
    ):
        # Genuinely poll the cancel hook between "trials" and stop dispatching once it fires.
        cancelled = False
        for _ in range(TOTAL):
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            ran["n"] += 1
            if ran["n"] == 3:
                ready_to_cancel.set()
                assert release_core.wait(10), "test did not release the paused optimizer"
            time.sleep(0.01)
        return SimpleNamespace(best=None, trials=[], cancelled=cancelled)

    monkeypatch.setattr(OptimizationService, "_run_core", _slow_run_core, raising=True)

    # Create the optimization row, then drive execute() as a task we can await (the route fires a
    # detached task we couldn't join — joining is what makes this assertion deterministic).
    spec_body = {"params": [{"path": "engine.max_positions", "values": list(range(TOTAL))}]}
    from photondesk.models import OptimizeSpec
    spec = OptimizeSpec(**spec_body)
    opt = service.create(session_id, PORTFOLIO_CONFIG, spec)
    opt_id = opt.id
    task = asyncio.create_task(
        service.execute(opt_id, session_id, PORTFOLIO_CONFIG, spec)
    )

    # Hold the fake core mid-run so scheduler or disk load cannot finish all
    # twenty trials before the real DELETE route has a chance to cancel it.
    try:
        assert await asyncio.to_thread(ready_to_cancel.wait, 10), "optimizer never started"
        r2 = await client.delete(f"/api/sessions/{session_id}/optimizations/{opt_id}")
        assert r2.status_code == 200, r2.text
        assert r2.json()["status"] == "cancelled"
    finally:
        release_core.set()
        await task

    # Cancellation actually stopped the core well before all TOTAL trials ran.
    assert ran["n"] < TOTAL, f"core ran {ran['n']} of {TOTAL} trials — cancel did not stop it"
    # Terminal status stays cancelled (never clobbered to completed by the finishing task).
    detail = (await client.get(
        f"/api/sessions/{session_id}/optimizations/{opt_id}")).json()
    assert detail["status"] == "cancelled"


@pytest.mark.asyncio
async def test_cancel_during_pending_window_is_honored(
    client_with_fake_core, monkeypatch,
):
    """R1.4: a cancel that lands while the row is still ``pending`` (BEFORE ``execute`` runs) must
    be honored — the core never starts and the row stays ``cancelled``.

    The legacy ``execute`` opened with an UNCONDITIONAL ``update_status('running')`` that clobbered a
    ``cancelled`` set in the pending window, so the optimization would run all its trials and finish
    ``completed`` despite a delivered cancel. We assert the opposite: with the cancel already set,
    ``_run_core`` is NEVER entered and the terminal status is ``cancelled``.
    """
    from photondesk.models import OptimizeSpec

    client, session_id = client_with_fake_core
    service = main_module._optimization_service
    store = main_module._optimization_store

    ran = {"n": 0}

    def _counting_run_core(
        self, base_config, param_space, param_targets, spec,
        should_cancel=None, on_trial_complete=None, opt_id=None, resume=False,
    ):
        ran["n"] += 1
        return _fake_result(3)

    monkeypatch.setattr(OptimizationService, "_run_core", _counting_run_core, raising=True)

    spec = OptimizeSpec(params=[{"path": "engine.max_positions", "values": [5, 10, 20]}])
    opt = service.create(session_id, PORTFOLIO_CONFIG, spec)
    opt_id = opt.id
    assert store.get(opt_id).status == "pending"

    # Cancel through the REAL DELETE route while still pending (before execute ever runs).
    r = await client.delete(f"/api/sessions/{session_id}/optimizations/{opt_id}")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "cancelled"

    # Now run execute(): it must short-circuit on the pre-set cancel, never touching the core.
    await service.execute(opt_id, session_id, PORTFOLIO_CONFIG, spec)

    assert ran["n"] == 0, "core ran despite a cancel delivered in the pending window"
    detail = (await client.get(
        f"/api/sessions/{session_id}/optimizations/{opt_id}")).json()
    assert detail["status"] == "cancelled"


@pytest.mark.asyncio
async def test_optimize_no_stuck_running_on_post_core_exception(
    client_with_fake_core, monkeypatch,
):
    """P1.12: an exception AFTER the core returns lands the row on ``failed`` (fail closed), never
    leaves it stuck on ``running``."""
    client, session_id = client_with_fake_core

    def _boom_persist(self, *a, **k):
        raise RuntimeError("persist boom")

    monkeypatch.setattr(OptimizationService, "_persist_trials", _boom_persist, raising=True)

    body = {"spec": {"params": [{"path": "engine.max_positions", "values": [5, 10]}]}}
    r = await client.post(f"/api/sessions/{session_id}/optimizations", json=body)
    assert r.status_code == 201, r.text
    opt_id = r.json()["id"]

    detail = await _poll_until_done(client, session_id, opt_id)
    assert detail["status"] == "failed"


@pytest.mark.asyncio
async def test_cancel_optimize_missing_404(client_with_fake_core):
    client, session_id = client_with_fake_core
    r = await client.delete(f"/api/sessions/{session_id}/optimizations/nonexistent")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_resume_route_dispatches_only_failed_or_interrupted(
    client_with_fake_core, monkeypatch
):
    client, session_id = client_with_fake_core
    service = main_module._optimization_service
    store = main_module._optimization_store
    from photondesk.models import OptimizeSpec

    spec = OptimizeSpec(
        params=[{"path": "engine.max_positions", "values": [5, 10]}],
        method="grid",
    )
    opt = service.create(session_id, PORTFOLIO_CONFIG, spec)
    store.update_status(opt.id, "interrupted")
    called = {}

    async def fake_execute(opt_id, sid, base, received_spec, *, resume=False):
        called.update(opt_id=opt_id, session_id=sid, resume=resume)

    monkeypatch.setattr(service, "execute", fake_execute)
    response = await client.post(
        f"/api/sessions/{session_id}/optimizations/{opt.id}/resume"
    )
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "pending"
    await asyncio.sleep(0)
    assert called == {"opt_id": opt.id, "session_id": session_id, "resume": True}

    store.update_status(opt.id, "completed")
    response = await client.post(
        f"/api/sessions/{session_id}/optimizations/{opt.id}/resume"
    )
    assert response.status_code == 409
