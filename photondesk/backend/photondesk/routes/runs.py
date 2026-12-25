"""Run API endpoints."""

import asyncio
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Response

from photondesk.models import (
    CodeExportOut,
    CompareFileRequest,
    ExplainRequest,
    ProbeOut,
    ProbeRequest,
    RunBarsOut,
    RunListPage,
    RunOut,
    RunPromoteUpdate,
    RunStart,
    RunSummary,
)

router = APIRouter(prefix="/api/sessions", tags=["runs"])
queue_router = APIRouter(prefix="/api/runs", tags=["runs"])

# "Nothing changed" shows an earlier run only when it was made by this backend
# process: after a restart (often an upgrade) the engine code may differ.
_PROCESS_STARTED = datetime.now(timezone.utc).isoformat()
_SYNTHETIC_SOURCES = {"demo_etf", "demo_intraday"}


def _get_session_store():
    from photondesk.main import _session_store
    if _session_store is None:
        raise RuntimeError("Session store not initialized")
    return _session_store


def _get_run_store():
    from photondesk.main import _run_store
    if _run_store is None:
        raise RuntimeError("Run store not initialized")
    return _run_store


@lru_cache(maxsize=64)  # a finished run keeps its files, and the check asks after every pause in typing
def _given_files(run_id: str) -> dict[str, str]:
    return _get_run_store().rts_bindings(run_id)


def script_bindings(session, text: str) -> dict[str, str]:
    """Local files for the paths a script names, as its last Test was given them: Test and the check read the same.
    A path that ``text`` no longer names, or a file that is gone, is left out."""
    from photontest.rts_import import _bind_rts_files, parse_rts_text

    last = _get_run_store().latest_completed_run(session.id, kind="rts_test") if session else None
    kept = {}
    for name, file in (_given_files(last.id) if last else {}).items():
        try:
            _bind_rts_files(parse_rts_text(text, source_path=session.origin_path, _file_bindings={name: file}), {name: file})
            kept[name] = file
        except (ValueError, OSError):
            pass
    return kept


def _get_run_manager():
    from photondesk.main import _run_manager
    if _run_manager is None:
        raise RuntimeError("Run manager not initialized")
    return _run_manager


def _build_effective_portfolio_config(session) -> dict | None:
    if session.portfolio_config is None:
        return None

    portfolio_config = dict(session.portfolio_config)
    if session.data_source is not None:
        portfolio_config["data_source"] = session.data_source
    if session.start_date is not None:
        portfolio_config["start_date"] = session.start_date
    if session.end_date is not None:
        portfolio_config["end_date"] = session.end_date
    if session.engine_options is not None:
        portfolio_config["engine_options"] = session.engine_options
    return portfolio_config


def _unchanged_since(path: Path, created_at: str) -> bool:
    """True when a local file was last written before the run was created."""
    try:
        return path.is_file() and path.stat().st_mtime < datetime.fromisoformat(created_at).timestamp()
    except (OSError, ValueError):
        return False


def _pts_inputs_unchanged(portfolio_config: dict, created_at: str) -> bool:
    """The data a PTS run reads is known not to have changed since ``created_at``.

    Only the bundled synthetic data and local files can be proven unchanged;
    providers (FlexData, yfinance, …), folders and anything else rerun.
    """
    source = str(portfolio_config.get("data_source") or "")
    if source not in _SYNTHETIC_SOURCES and not _unchanged_since(Path(source).expanduser(), created_at):
        return False
    benchmark = str(portfolio_config.get("benchmark_source") or "")
    if benchmark and benchmark not in _SYNTHETIC_SOURCES and not _unchanged_since(Path(benchmark).expanduser(), created_at):
        return False
    # An option naming a local file (a universe or metadata file) must be unchanged too.
    for value in (portfolio_config.get("engine_options") or {}).values():
        if isinstance(value, str) and ("/" in value or "\\" in value):
            candidate = Path(value).expanduser()
            if candidate.exists() and not _unchanged_since(candidate, created_at):
                return False
    return True


def _rts_test_unchanged(session, previous, body: RunStart) -> bool:
    """The earlier RTS Test ran this script text, its Include files, options and data as they are now."""
    from photontest.rts_variants import _snapshot, _source_hash, reusable_data_used

    from photondesk.services.script_history import run_fields

    store = _get_run_store()
    if (store.get_source(previous.id) or {}).get("source_text") != session.source_text:
        return False
    # Saving the text as a new script version since: a new run carries that version.
    if store.script_labels(previous.id) != run_fields(session.origin_path, session.source_text):
        return False
    payload = store.result_payload(previous.id) or {}
    saved = payload.get("rts") or {}
    if (saved.get("engine_options") or {}) != (body.engine_options or {}) or not saved.get("data_used"):
        return False
    # Asked-for extras must be in the earlier run (an earlier run may hold more).
    if body.include_pnl_attribution and payload.get("pnl_attribution") is None:
        return False
    if body.include_refused_entries and payload.get("refused_entries") is None:
        return False
    files = _snapshot(session.origin_path, session.source_text)[3]
    saved_hash = saved.get("resolved_source_sha256")
    if (saved_hash != _source_hash(files)) if saved_hash else len(files) != 1:
        return False
    used = reusable_data_used(session.origin_path, source_text=session.source_text,
                              engine_options=body.engine_options)
    return used is not None and used == saved["data_used"]


def _same_run_config(previous_config, portfolio_config) -> bool:
    """Same config for the run: no field differs and the strategies keep their order.

    ``config_diff`` matches strategies by name for display; their order still ranks
    equal-score entries over shared cash, so a reordered list is another backtest.
    """
    from photondesk.routes.run_diff import config_diff

    def order(config):
        return [s.get("name") for s in config.get("strategies") or [] if isinstance(s, dict)]

    return (bool(previous_config) and not config_diff(previous_config, portfolio_config)
            and order(previous_config) == order(portfolio_config))


async def _reusable_run(session, kind: str, body: RunStart, portfolio_config: dict | None):
    """The earlier run that this one would repeat exactly, or None (then it runs).

    Exact means: same script or config, same data inputs (by file identity, via
    ``reusable_data_used`` for RTS), and made by this backend process. When the
    inputs cannot be established the run goes ahead.
    """
    if kind not in ("backtest", "rts_test"):
        return None
    store = _get_run_store()
    previous = store.latest_completed_run(session.id, kind=None if kind == "backtest" else kind)
    if previous is None or previous.created_at < _PROCESS_STARTED:
        return None
    try:
        if kind == "backtest":
            previous_config = (store.get_source(previous.id) or {}).get("portfolio_config")
            # StoreValue and Prices: rows have no stored-data identity yet: a config that reads them always runs.
            same = (_same_run_config(previous_config, portfolio_config)
                    and not (portfolio_config or {}).get("datasets")
                    and _pts_inputs_unchanged(portfolio_config, previous.created_at))
        else:
            same = await asyncio.to_thread(_rts_test_unchanged, session, previous, body)
    except Exception:
        return None  # identity not established: run it
    return store.get(previous.id) if same else None


@router.post("/{session_id}/run", response_model=RunOut, status_code=201)
async def start_run(session_id: str, body: RunStart | None = None):
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    body = body or RunStart()
    kind = body.kind
    portfolio_config = None
    if kind == "backtest":
        portfolio_config = _build_effective_portfolio_config(session)
        if not portfolio_config:
            raise HTTPException(status_code=400, detail="Session has no portfolio config")
    elif session.source_format != "rts" or not session.origin_path:
        raise HTTPException(status_code=400, detail="RTS runs need a session opened from an .rts file")
    if (body.open_holdout or body.reopen) and kind != "rts_test":
        raise HTTPException(status_code=400, detail="Only the Test of a script can open the days set aside")
    if body.follow:
        from photondesk.routes.script_reports import script_follows
        from photontest.research.follow import KEPT_OPEN
        frozen = script_follows(session).get(body.follow)
        if kind != "rts_test" or frozen is None:
            raise HTTPException(status_code=404, detail="This script has no such follow")
        path, frozen = frozen
        return await _get_run_manager().submit_run(
            session_id, None, source={"source_text": frozen["text"], "source_format": "rts", "source_kind": "session"},
            rts={"kind": kind, "origin_path": session.origin_path, "source_text": frozen["text"], "follow": str(path),
                 "data": frozen["data"], "bindings": frozen["bindings"], "engine_options": {**frozen["options"], **KEPT_OPEN},
                 **body.model_dump(include={"include_pnl_attribution", "include_refused_entries"}, exclude_none=True)})
    if not body.rerun and not body.open_holdout:
        # Nothing changed: show the earlier run at once (the user can still run it again).
        earlier = await _reusable_run(session, kind, body, portfolio_config)
        if earlier is not None:
            earlier.reused = True
            earlier.repeats_run_number = earlier.run_number
            return earlier
    if kind != "backtest":
        # Authored RTS runs through run_rts; the run keeps the text it was given.
        text = session.source_text or ""
        from photondesk.services.script_history import run_fields
        from photontest.rts_variants import _snapshot, _source_hash

        resolved = None
        if kind == "rts_test":
            try:
                # Identifies the script with its Include files, for a later "nothing changed".
                resolved = _source_hash(_snapshot(session.origin_path, text)[3])
            except Exception:
                pass  # the run reports the script's own problem
        return await _get_run_manager().submit_run(
            session_id, None,
            source={"source_text": text, "source_format": "rts", "source_kind": "session",
                    **run_fields(session.origin_path, text)},
            rts={
                "kind": kind, "origin_path": session.origin_path, "source_text": text,
                **({"resolved_source_sha256": resolved} if resolved else {}),
                **{
                    name: value for name, value in (
                        ("bindings", script_bindings(session, text) or None),
                        ("include_pnl_attribution", body.include_pnl_attribution),
                        ("include_refused_entries", body.include_refused_entries),
                        ("engine_options", body.engine_options),
                        ("open_holdout", body.open_holdout),
                        ("reopen", body.reopen or None),
                    ) if value is not None
                },
            },
        )
    from photondesk.services.run_source import snapshot_source

    source = snapshot_source(session, portfolio_config)
    previous = _get_run_store().latest_completed_run(session_id)
    result = await _get_run_manager().submit_run(session_id, portfolio_config, source=source)
    if previous is not None:
        previous_config = (_get_run_store().get_source(previous.id) or {}).get("portfolio_config")
        if _same_run_config(previous_config, portfolio_config):
            result.repeats_run_number = previous.run_number
    return result


@router.post("/{session_id}/probe", response_model=ProbeOut)
def probe_session(session_id: str, body: ProbeRequest | None = None):
    """One-click probe: count entry-signal matches before a full backtest (X25).

    Builds the effective portfolio config (same merge the run route uses), loads
    data via the photontest adapter, and counts how often each strategy's entry
    condition fires. An optional ``expression`` overrides the first strategy's
    entry condition (used by the agent's ``probe_signals`` tool).
    """
    from photondesk.services.probe_service import probe_session_signals

    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    portfolio_config = _build_effective_portfolio_config(session)
    if not portfolio_config:
        raise HTTPException(status_code=400, detail="Session has no portfolio config")
    expression = body.expression if body else None
    return probe_session_signals(
        portfolio_config,
        data_source=portfolio_config.get("data_source"),
        expression=expression,
    )


@router.post("/{session_id}/export-code", response_model=CodeExportOut)
def export_session_code(session_id: str):
    """Export the session's EFFECTIVE config as a runnable standalone .py (L13).

    Uses the same effective-config merge the run/probe routes use, so the
    exported script reproduces exactly what a Run would execute.
    """
    from photondesk.services.code_export import (
        export_portfolio_config_to_python,
        suggest_export_filename,
    )

    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    portfolio_config = _build_effective_portfolio_config(session)
    if not portfolio_config:
        raise HTTPException(status_code=400, detail="Session has no portfolio config")
    label = session.name or portfolio_config.get("name")
    code = export_portfolio_config_to_python(
        portfolio_config, run_label=f"session '{label}'" if label else None
    )
    return CodeExportOut(
        filename=suggest_export_filename(portfolio_config.get("name") or session.name),
        code=code,
    )


@router.post("/{session_id}/runs/{run_id}/export-code", response_model=CodeExportOut)
def export_run_code(session_id: str, run_id: str):
    """Export a specific run's FROZEN config as a runnable standalone .py (L13).

    A run snapshots the portfolio_config it executed, so this reproduces the
    historical run exactly (independent of later session edits).
    """
    from photondesk.services.code_export import (
        export_portfolio_config_to_python,
        suggest_export_filename,
    )

    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if not run.portfolio_config:
        raise HTTPException(status_code=400, detail="Run has no portfolio config")
    code = export_portfolio_config_to_python(
        run.portfolio_config, run_label=f"run #{run.run_number}"
    )
    return CodeExportOut(
        filename=suggest_export_filename(run.portfolio_config.get("name")),
        code=code,
    )


def _script_source(session_id: str, run_id: str) -> dict:
    """The text a run kept and the script file its session was opened from (None for other runs)."""
    session = _get_session_store().get(session_id)
    return {"source_text": (_get_run_store().get_source(run_id) or {}).get("source_text"),
            "origin_path": session.origin_path if session is not None else None}


@router.post("/{session_id}/runs/{run_id}/explain")
def explain_run_trade(session_id: str, run_id: str, body: ExplainRequest) -> dict:
    """Why one entry did or did not happen, from what the run recorded or one rerun of the same inputs."""
    from photondesk.services.explain_service import explain_run_entry

    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    refused = _get_run_store().get_strategy_data(run_id).get("refused_entries")
    try:
        return explain_run_entry(run, strategy=body.strategy, symbol=body.symbol, date=body.date,
                                 trade_index=body.trade_index, refused=refused, **_script_source(session_id, run_id))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/runs/{run_id}/compare-file")
def compare_run_with_file(session_id: str, run_id: str, body: CompareFileRequest) -> dict:
    """Since when the trades in a CSV file differ from this run's, and why. The file is not kept."""
    from photondesk.services.file_compare import compare_file

    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    strategies = _get_run_store().get_strategy_data(run_id).get("strategy_metrics") or []
    try:
        return compare_file(run, strategies, body.name, body.text, **_script_source(session_id, run_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _without_lists(value):
    return {key: _without_lists(item) for key, item in value.items() if not isinstance(item, list)} if isinstance(value, dict) else value


def _runs_with_days_set_aside(session_id: str) -> set[str]:
    """The session's script runs that reach into the days its script has set aside, before or after the run was made."""
    from photondesk.routes.script_reports import session_holdout

    try:
        start = session_holdout(session_id)["start"]
    except (HTTPException, OSError, ValueError):
        return set()  # no script, or one that does not read: no days to name
    return _get_run_store().script_runs_reaching(session_id, start) if start else set()


@router.get("/{session_id}/runs", response_model=list[RunSummary])
def list_runs(session_id: str):
    runs, seen = _get_run_store().list_runs(session_id), _runs_with_days_set_aside(session_id)
    for run in runs:
        run.shows_days_set_aside = run.id in seen
    return runs


@router.get("/{session_id}/runs/{run_id}", response_model=RunOut)
def get_run(session_id: str, run_id: str):
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    tables = (run.rts or {}).get("tables") or {}
    if run.kind == "rts_test" and "stats" in tables:
        # One row per day and strategy, tens of thousands: the page asks for them when it shows them.
        stats = tables["stats"]
        run.rts = {**run.rts, "tables": {**tables, "stats": {**stats, "rows": [], "row_count": len(stats["rows"])}}}
    for key in ("realtest_accounting", "strategy_percent"):  # the page reads what they say, not their values per bar
        if kept := (run.equity_series or {}).get(key):
            run.equity_series[key] = _without_lists(kept)
    run.shows_days_set_aside = run_id in _runs_with_days_set_aside(session_id)
    return run


@router.get("/{session_id}/runs/{run_id}/tables/{name}")
def get_run_table(session_id: str, run_id: str, name: str) -> dict:
    """One whole table of a script run, such as a Test's stats history, which the run itself leaves out."""
    run = _get_run_store().get(run_id)
    table = ((run.rts or {}).get("tables") or {}).get(name) if run and run.session_id == session_id else None
    if table is None:
        raise HTTPException(status_code=404, detail="Table not found")
    return table


@router.get("/{session_id}/runs/{run_id}/files/{name:path}")
def get_run_file(session_id: str, run_id: str, name: str):
    """Download a file an RTS run wrote; ``name`` must be one the run stored."""
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    content = _get_run_store().get_file(run_id, name)
    if content is None:
        raise HTTPException(status_code=404, detail="File not found")
    filename = PurePosixPath(name).name.replace('"', "")
    disposition = f'attachment; filename="{filename}"'
    if not filename.isascii():
        # Headers are Latin-1; a non-ASCII script name goes in the RFC 5987 form.
        fallback = filename.encode("ascii", "replace").decode().replace("?", "_")
        disposition = f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename)}"
    return Response(
        content,
        media_type="text/csv" if filename.lower().endswith(".csv") else "application/octet-stream",
        headers={"Content-Disposition": disposition},
    )


@router.get("/{session_id}/runs/{run_id}/execution-preview")
def get_execution_preview(session_id: str, run_id: str) -> dict | None:
    """Return the preview already sealed into a managed run receipt.

    This endpoint is deliberately a projection over the immutable receipt. It
    does not load data, resolve defaults, or recompute any execution assumption.
    A run whose receipt has no preview (RTS script runs, older runs) answers
    ``null``: not applicable, not an error.
    """
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    receipt = run.receipt or {}
    data = receipt.get("data")
    preview = data.get("execution_preview") if isinstance(data, dict) else None
    return preview if isinstance(preview, dict) else None

@router.post("/{session_id}/runs/{run_id}/cancel", response_model=RunOut)
def cancel_run(session_id: str, run_id: str):
    """Cancel queued work or terminate its isolated worker process tree."""
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status not in ("pending", "queued", "running"):
        raise HTTPException(
            status_code=409, detail=f"Cannot cancel a run with status '{run.status}'"
        )
    result = _get_run_manager().cancel_run(run_id)
    if result is None:
        # Raced to a terminal state between the check and the cancel.
        raise HTTPException(status_code=409, detail="Run is no longer cancellable")
    return result


@router.patch("/{session_id}/runs/{run_id}/promote", response_model=RunOut)
def promote_run(session_id: str, run_id: str, body: RunPromoteUpdate):
    """Promote/shortlist a run (L14): set its favorite flag and/or tags.

    Both fields are optional — a caller may flip ``favorite`` without touching
    ``tags`` and vice versa. Returns the updated run.
    """
    store = _get_run_store()
    run = store.get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if body.favorite is not None:
        store.set_run_favorite(run_id, body.favorite)
    if body.tags is not None:
        store.set_run_tags(run_id, body.tags)
    return store.get(run_id)


@router.delete("/{session_id}/runs/{run_id}", status_code=204)
def delete_run(session_id: str, run_id: str):
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status in ("pending", "running"):
        raise HTTPException(status_code=409, detail="Cannot delete a running run")
    _get_run_store().delete_run(run_id)


@router.get("/{session_id}/runs/{run_id}/extended-metrics")
def get_extended_metrics(session_id: str, run_id: str):
    """Compute extended risk metrics for a completed run."""
    from photondesk.services.metrics_calculator import compute_extended_metrics

    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    return compute_extended_metrics(run.metrics, run.trades)


@router.get("/{session_id}/runs/{run_id}/bars", response_model=RunBarsOut)
def get_run_bars(
    session_id: str,
    run_id: str,
    symbol: str = Query(...),
    start: str | None = None,
    end: str | None = None,
):
    """Load per-symbol OHLC bars for a completed run (for trade drill-down charts).

    The bars come from the data the run read; when those bars cannot be read again, the
    answer says why. Returns bars=[] for an unknown symbol/empty range.
    """
    from photondesk.services.bars_service import load_run_bars

    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        bars, note = load_run_bars(run, symbol, start, end, **_script_source(session_id, run_id))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RunBarsOut(symbol=symbol, bars=bars, note=note)


@queue_router.get("/queue", response_model=list[RunSummary])
def get_run_queue():
    """Get all queued/running runs."""
    return _get_run_store().list_active_runs()


@queue_router.post("/reclaim")
def reclaim_old_runs(
    keep_latest: int = Query(1000, ge=0, le=100_000),
    dry_run: bool = False,
) -> dict[str, int]:
    """Preview or reclaim old disposable terminal runs.

    Active, favorited, workflow-owned, journaled, annotated, and analyzed runs
    are protected regardless of the requested count.
    """
    return _get_run_store().reclaim_terminal_runs(
        keep_latest=keep_latest, dry_run=dry_run
    )


@queue_router.get("", response_model=RunListPage)
def list_recent_runs(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    sort: str = "created_at",
    order: str = "desc",
    status: str | None = None,
    session_id: str | None = None,
    q: str | None = None,
    favorite: bool | None = None,
    standalone: bool | None = None,
):
    """List recent runs across all sessions for the overview table.

    Returns an ``{items, total}`` envelope (X12): ``items`` is the current page
    (capped by ``limit``/``offset``) and ``total`` is the full filtered count so
    the UI can paginate accurately. ``favorite=true`` restricts to the shortlist
    (L14).
    """
    store = _get_run_store()
    items = store.list_recent_runs(
        limit=limit,
        offset=offset,
        sort=sort,
        order=order,
        status=status,
        session_id=session_id,
        q=q,
        favorite=favorite,
        standalone=standalone,
    )
    total = store.count_recent_runs(
        status=status, session_id=session_id, q=q, favorite=favorite,
        standalone=standalone,
    )
    return RunListPage(items=items, total=total)
