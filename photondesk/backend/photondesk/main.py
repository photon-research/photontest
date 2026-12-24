# backend/photondesk/main.py
"""PhotonDesk FastAPI application."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from importlib.metadata import PackageNotFoundError, version
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from photondesk.config import DB_PATH
from photondesk.db import get_connection, init_db
from photondesk.routes.sessions import router as sessions_router
from photondesk.routes.runs import router as runs_router
from photondesk.routes.runs import queue_router as runs_queue_router
from photondesk.routes.agent import router as agent_router
from photondesk.routes.data import router as data_router
from photondesk.routes.workspaces import router as workspaces_router
from photondesk.routes.ws import router as ws_router
from photondesk.routes.expressions import router as expressions_router
from photondesk.routes.run_diff import router as run_diff_router
from photondesk.routes.run_diff import global_router as run_diff_global_router
try:
    # The PhotonLive Pro screens' backend. The free PhotonTest leaves it out; the
    # Desk then mounts no live routes and its shell hides the Live button.
    from photondesk.routes.live import router as live_router
    from photondesk.services.live_bridge import LiveBridge
    from photondesk.services.live_daemons import load_bridges
except ModuleNotFoundError as exc:
    if exc.name != "photondesk.routes.live":
        raise
    live_router = LiveBridge = load_bridges = None
from photondesk.routes.sweeps import router as sweeps_router
from photondesk.routes.optimize import router as optimize_router
from photondesk.routes.experiments import router as experiments_router
from photondesk.routes.analysis import router as analysis_router
from photondesk.routes.annotations import router as annotations_router
from photondesk.routes.journal import router as journal_router
from photondesk.routes.library import router as library_router
from photondesk.routes.settings import router as settings_router
from photondesk.routes.realtest import router as realtest_router
from photondesk.routes.python_strategies import router as python_strategies_router
from photondesk.routes.support import router as support_router
from photondesk.routes.share import router as share_router
from photondesk.routes.compare import router as compare_router
from photondesk.routes.run_history import router as run_history_router
from photondesk.routes.script_history import router as script_history_router
from photondesk.routes.engine_options import router as engine_options_router
from photondesk.services.session_store import SessionStore
from photondesk.services.run_store import RunStore
from photondesk.services.run_manager import RunManager
from photondesk.services.agent_message_store import AgentMessageStore
from photondesk.services.agent_service import AgentService
from photondesk.services.workspace_store import WorkspaceStore
from photondesk.services.sweep_store import SweepStore
from photondesk.services.sweep_service import SweepService
from photondesk.services.optimization_store import OptimizationStore
from photondesk.services.optimizer_service import OptimizationService
from photondesk.services.experiment_store import ExperimentStore
from photondesk.services.monte_carlo import MonteCarloService
from photondesk.services.walk_forward import WalkForwardService
from photondesk.services.annotation_store import AnnotationStore
from photondesk.services.journal_store import JournalStore
from photondesk.services.library_service import LibraryService
from photondesk.services.task_supervisor import TaskSupervisor
from photondesk.services.comparison_store import ComparisonStore
from photondesk.services.engine_warmup import EngineWarmup


def _product_version() -> str:
    """Version of the photontest code being run: the imported package's own version.

    ``photontest.__version__`` is the source checkout's version too, so no pyproject
    parsing (tomllib is Python 3.11+); without photontest, the installed metadata.
    """
    try:
        from photontest import __version__
        return __version__
    except ImportError:  # photontest is optional for PhotonDesk imports
        pass
    try:
        return version("photontest")
    except PackageNotFoundError:
        return "0.11.0.post1"


PRODUCT_VERSION = _product_version()

_frontend_version: str | None = None
logger = logging.getLogger(__name__)

_session_store: SessionStore | None = None
_run_store: RunStore | None = None
_run_manager: RunManager | None = None
_agent_message_store: AgentMessageStore | None = None
_agent_service: AgentService | None = None
_embedded_agent_capability: dict = {
    "status": "disabled",
    "reason_code": "EMBEDDED_AGENT_DISABLED",
    "provider": None,
    "model": None,
}
_workspace_store: WorkspaceStore | None = None
_live_bridge: "LiveBridge | None" = None
# Every named live daemon; the first is `_live_bridge`, the default.
_live_bridges: "list[LiveBridge]" = []
_sweep_store: SweepStore | None = None
_sweep_service: SweepService | None = None
_optimization_store: OptimizationStore | None = None
_experiment_store: ExperimentStore | None = None
_optimization_service: OptimizationService | None = None
_monte_carlo_service: MonteCarloService | None = None
_walk_forward_service: WalkForwardService | None = None
_annotation_store: AnnotationStore | None = None
_journal_store: JournalStore | None = None
_library_service: LibraryService | None = None
_comparison_store: ComparisonStore | None = None
_engine_warmup = EngineWarmup()
_task_supervisor = TaskSupervisor()


def _embedded_agent_readiness() -> tuple[dict, object | None]:
    """Load shared settings once and expose only safe labels to PhotonDesk."""
    if os.environ.get("PHOTONDESK_EMBEDDED_AGENT", "").strip().lower() != "on":
        return ({"status": "disabled", "reason_code": "EMBEDDED_AGENT_DISABLED", "provider": None, "model": None}, None)
    try:
        from photontest.app_services.domain.llm_settings import (
            LLMProvider,
            get_llm_settings_store,
        )

        settings = get_llm_settings_store().load()
        config = settings.get_active_config()
        if config is None or not config.enabled:
            return ({"status": "blocked", "reason_code": "ACTIVE_PROVIDER_DISABLED", "provider": None, "model": None}, None)
        provider = config.provider
        has_key = provider == LLMProvider.LOCAL or bool((config.api_key or "").strip())
        if not (has_key and (config.base_url or "").strip() and (config.default_model or "").strip()):
            return ({
                "status": "blocked",
                "reason_code": "PROVIDER_CONFIGURATION_REQUIRED",
                "provider": provider.value,
                "model": config.default_model or None,
            }, None)
        return ({
            "status": "ready",
            "reason_code": "READY",
            "provider": provider.value,
            "model": config.default_model,
        }, settings)
    except Exception:
        logger.warning(
            "Embedded copilot settings are unavailable; disabling the optional surface",
            exc_info=True,
        )
        return ({
            "status": "blocked",
            "reason_code": "PROVIDER_SETTINGS_UNAVAILABLE",
            "provider": None,
            "model": None,
        }, None)


def _initialize_embedded_agent() -> None:
    global _agent_message_store, _agent_service, _embedded_agent_capability
    _agent_message_store = None
    _agent_service = None
    _embedded_agent_capability, settings = _embedded_agent_readiness()
    if settings is None:
        return
    from photontest.app_services.services.llm_provider import LLMClient

    message_store = AgentMessageStore(get_connection(DB_PATH))
    _agent_message_store = message_store
    _agent_service = AgentService(
        _session_store,
        _run_store,
        message_store,
        llm_client=LLMClient(settings),
    )


def clear_embedded_agent_history(session_id: str) -> None:
    """Use a short-lived connection so disabled users can erase old history."""
    connection = get_connection(DB_PATH)
    try:
        AgentMessageStore(connection).clear(session_id)
    finally:
        connection.close()


def _lock_database():
    """The held lock on the database, or None while another Desk has it. The system frees it when Desk dies."""
    from photontest.utils.lockfile import LockTimeout, file_lock

    lock = file_lock(DB_PATH, timeout=0)
    try:
        lock.__enter__()
    except LockTimeout:
        return None
    except OSError:  # a read-only folder or a network drive: Desk starts as if it were alone
        return nullcontext()
    return lock


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _session_store, _run_store, _run_manager, _agent_message_store, _agent_service, _embedded_agent_capability, _workspace_store, _live_bridge, _live_bridges, _sweep_store, _sweep_service, _optimization_store, _experiment_store, _optimization_service, _monte_carlo_service, _walk_forward_service, _annotation_store, _journal_store, _library_service, _task_supervisor, _comparison_store
    init_db(DB_PATH)
    session_conn = get_connection(DB_PATH)
    run_conn = get_connection(DB_PATH)
    workspace_conn = get_connection(DB_PATH)
    sweep_conn = get_connection(DB_PATH)
    optimization_conn = get_connection(DB_PATH)
    experiment_conn = get_connection(DB_PATH)
    monte_carlo_conn = get_connection(DB_PATH)
    walk_forward_conn = get_connection(DB_PATH)
    annotation_conn = get_connection(DB_PATH)
    journal_conn = get_connection(DB_PATH)
    _session_store = SessionStore(session_conn)
    _run_store = RunStore(run_conn)
    # Threads/tasks do not survive a process restart. Fail visibly instead of
    # leaving stale work looking indefinitely active or silently successful.
    # Unfinished work belongs to a Desk that is gone only when no other Desk uses this database.
    lock = _lock_database()
    alone = lock is not None

    async def take_over():  # once the other Desk closes, so the next one leaves this Desk's runs alone
        nonlocal lock
        while lock is None:
            await asyncio.sleep(1)
            lock = _lock_database()

    waiting = asyncio.create_task(take_over())
    if alone:
        _run_store.recover_interrupted_runs()
    _task_supervisor.start()
    _run_manager = RunManager(_run_store, task_supervisor=_task_supervisor, warmup=_engine_warmup)
    # Without the Rust core: compile (or load) the Python engine now, so the first run does not.
    _engine_warmup.start()
    _workspace_store = WorkspaceStore(workspace_conn)
    _live_bridges = load_bridges() if live_router is not None else []
    _live_bridge = _live_bridges[0] if _live_bridges else None
    _sweep_store = SweepStore(sweep_conn)
    if alone:
        _sweep_store.recover_interrupted_sweeps()
    _optimization_store = OptimizationStore(optimization_conn)
    if alone:
        _optimization_store.recover_interrupted_optimizations()
    _experiment_store = ExperimentStore(experiment_conn)
    _sweep_service = SweepService(
        _sweep_store, _run_store, _run_manager, experiment_store=_experiment_store
    )
    _optimization_service = OptimizationService(
        _optimization_store,
        _run_store,
        _run_manager,
        experiment_store=_experiment_store,
    )
    _initialize_embedded_agent()
    _monte_carlo_service = MonteCarloService(
        monte_carlo_conn, run_store=_run_store, experiment_store=_experiment_store
    )
    if alone:
        _monte_carlo_service.recover_interrupted_jobs()
    _walk_forward_service = WalkForwardService(
        walk_forward_conn, run_store=_run_store, experiment_store=_experiment_store
    )
    _annotation_store = AnnotationStore(annotation_conn)
    _journal_store = JournalStore(journal_conn)
    library_conn = get_connection(DB_PATH)
    _library_service = LibraryService(library_conn)
    comparison_conn = get_connection(DB_PATH)
    _comparison_store = ComparisonStore(comparison_conn)
    try:
        yield
    finally:
        _engine_warmup.stop()
        await _task_supervisor.shutdown()
        _run_manager.close()
        if _agent_service is not None:
            _agent_service.close()
        session_conn.close()
        run_conn.close()
        if _agent_message_store is not None:
            _agent_message_store.close()
        workspace_conn.close()
        sweep_conn.close()
        optimization_conn.close()
        experiment_conn.close()
        monte_carlo_conn.close()
        walk_forward_conn.close()
        annotation_conn.close()
        journal_conn.close()
        library_conn.close()
        comparison_conn.close()
        waiting.cancel()
        if lock is not None:
            lock.__exit__(None, None, None)
    _session_store = None
    _run_store = None
    _run_manager = None
    _agent_message_store = None
    _agent_service = None
    _workspace_store = None
    _live_bridge = None
    _live_bridges = []
    _sweep_store = None
    _sweep_service = None
    _optimization_store = None
    _experiment_store = None
    _optimization_service = None
    _monte_carlo_service = None
    _walk_forward_service = None
    _annotation_store = None
    _journal_store = None
    _library_service = None
    _comparison_store = None


app = FastAPI(title="PhotonDesk", version=PRODUCT_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3201", "http://127.0.0.1:3201"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions_router)
app.include_router(runs_router)
app.include_router(runs_queue_router)
app.include_router(agent_router)
app.include_router(data_router)
app.include_router(workspaces_router)
app.include_router(ws_router)
app.include_router(expressions_router)
app.include_router(run_diff_router)
app.include_router(run_diff_global_router)
_capability = os.environ.get("PHOTONDESK_CAPABILITY_TOKEN", "").strip()
if _capability and live_router is not None:
    app.include_router(live_router)


LIVE_NOT_INSTALLED = (
    "PhotonLive Pro is not installed. The free PhotonTest backtests and writes order sheets; "
    "live trading is PhotonLive Pro, a separate product with a free trial."
)


async def live_not_installed(rest: str) -> PlainTextResponse:
    # A saved Live tab or a digest link in a free copy reads this instead of a bare 404.
    return PlainTextResponse(LIVE_NOT_INSTALLED, status_code=404)


if live_router is None:
    app.add_api_route("/api/live/{rest:path}", live_not_installed, include_in_schema=False,
                      methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
app.include_router(sweeps_router)
app.include_router(optimize_router)
app.include_router(experiments_router)
app.include_router(analysis_router)
app.include_router(annotations_router)
app.include_router(journal_router)
app.include_router(library_router)
app.include_router(settings_router)
from photondesk.routes.rts_agent import router as rts_agent_router
app.include_router(rts_agent_router)
from photondesk.routes.agent_gui import router as agent_gui_router
app.include_router(agent_gui_router)
app.include_router(realtest_router)
app.include_router(python_strategies_router)
app.include_router(support_router)
app.include_router(share_router)
app.include_router(compare_router)
app.include_router(run_history_router)
app.include_router(script_history_router)
app.include_router(engine_options_router)


app.state.local_capability_enabled = bool(_capability)
if _capability:
    from photondesk.security import LocalCapabilityMiddleware

    _allowed_host = os.environ.get("PHOTONDESK_ALLOWED_HOST", "").strip()
    _origin = os.environ.get("PHOTONDESK_ORIGIN", "").strip()
    app.add_middleware(
        LocalCapabilityMiddleware,
        capability=_capability,
        allowed_hosts={_allowed_host},
        allowed_origins={_origin},
    )


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "version": PRODUCT_VERSION,
        "frontend_version": _frontend_version,
        "engine_warmup": _engine_warmup.snapshot(),
        # Live routes are mounted only with the launcher's capability; the shell
        # skips its live daemon probe when they are not (no 404 on every focus).
        "live_routes": bool(_capability) and live_router is not None,
    }


if os.environ.get("PHOTONDESK_SERVE_STATIC") == "1":
    from urllib.parse import parse_qs

    from photondesk import config, runtime
    from photondesk.assets import validate_assets
    from photondesk.security import COOKIE_NAME, _has_capability

    _static_root = Path(__file__).resolve().parent / "static"
    _asset_manifest = validate_assets(_static_root, expected_version=PRODUCT_VERSION)
    _frontend_version = _asset_manifest["product_version"]

    # Its script goes on once the browser is signed in. A link on another site brings no cookie at first either: then the
    # script's own request, from this page, does.
    def _sign_in(status: int) -> HTMLResponse:
        return HTMLResponse(f"""<!doctype html><meta charset="utf-8"><title>PhotonDesk</title>
<body style="font: 16px system-ui; max-width: 36em; margin: 4em auto; padding: 0 1em">
<h1>PhotonDesk</h1><p>This browser has not been signed in. Click the PhotonDesk icon, or run <b>photondesk</b> in a terminal.</p>
<form method="post" action="/start"><label>Or enter the start code <input name="code" autocomplete="off" autofocus></label>
<button>Open</button></form><p>It is in the first line of <code>{config.START_PAGE.name}</code>, the file photondesk names in its
terminal. Each code works once.</p>
<script>fetch("/api/health").then(r => r.ok && location.replace(location.pathname == "/start" ? "/" : location.href))</script>""",
                            status_code=status, headers={"Cache-Control": "no-store"})

    @app.post("/start", include_in_schema=False)
    async def start(request: Request):
        code = parse_qs((await request.body()).decode("utf-8", "replace")).get("code", [""])[0].strip()
        if not runtime.use_start_code(code, os.environ["PHOTONDESK_ORIGIN"]):
            return _sign_in(403)
        response = _sign_in(200)
        response.set_cookie(
            COOKIE_NAME,
            _capability,
            max_age=365 * 86400,  # a bookmark works tomorrow too; the next start of Desk makes a new key
            httponly=True,
            samesite="strict",
            secure=False,  # loopback HTTP; the capability never leaves this origin
        )
        return response

    @app.get("/")
    async def installed_index(request: Request):
        # Never cached: a stored page after a restart lacks the new cookie, and every call then gets 403.
        if not _has_capability(request.headers, _capability):
            return _sign_in(403)
        return FileResponse(_static_root / "index.html", headers={"Cache-Control": "no-store"})

    @app.api_route(
        "/api/{missing_path:path}",
        methods=["DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"],
        include_in_schema=False,
    )
    async def installed_missing_api(missing_path: str):
        """Keep unknown API paths out of the frontend fallback for every method."""
        raise HTTPException(status_code=404)

    @app.get("/{asset_path:path}")
    async def installed_asset(asset_path: str, request: Request):
        if asset_path == "api" or asset_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404)
        requested = (_static_root / asset_path).resolve()
        try:
            requested.relative_to(_static_root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404) from exc
        if requested.is_file():
            return FileResponse(requested)
        # Client-side routes use the same authenticated application bootstrap.
        return await installed_index(request)
