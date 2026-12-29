"""Worker process entrypoint - runs in subprocess, communicates via stdout."""
from __future__ import annotations
import os, sys, time, json, traceback
import logging
from datetime import datetime
from pathlib import Path
from .protocol import encode_event, ProgressEvent, LogEvent, ResultEvent, ErrorEvent

logger = logging.getLogger(__name__)

# Global event log file handle for persistence
_event_log_file = None

def emit(event):
    """Write event to stdout for parent process and to event log file."""
    global _event_log_file
    encoded = encode_event(event)
    print(encoded, flush=True)
    # Also persist to worker_events.jsonl if available
    if _event_log_file is not None:
        try:
            _event_log_file.write(encoded + "\n")
            _event_log_file.flush()
        except Exception as e:
            # Don't crash the worker due to log I/O, but surface the issue and
            # stop trying to write to a broken handle (disk full, permission, etc).
            try:
                logger.warning("Event log write failed; disabling worker_events.jsonl: %s", e)
            except Exception:
                pass
            _event_log_file = None

def _init_event_log(artifact_path: str) -> None:
    """Initialize event log file for persistence."""
    global _event_log_file
    log_path = Path(artifact_path) / "worker_events.jsonl"
    try:
        _event_log_file = open(log_path, "w", encoding="utf-8")
        # Write metadata header
        _event_log_file.write(json.dumps({
            "type": "meta", "ts": datetime.now().isoformat(), "artifact_path": artifact_path
        }) + "\n")
        _event_log_file.flush()
    except Exception:
        _event_log_file = None
    # Write PID file for external process detection
    try:
        import os
        pid_path = Path(artifact_path) / "worker.pid"
        pid_path.write_text(str(os.getpid()), encoding="utf-8")
    except Exception as e:
        try:
            logger.debug("PID file write failed: %s", e)
        except Exception:
            pass

def _close_event_log() -> None:
    """Close event log file."""
    global _event_log_file
    if _event_log_file is not None:
        try:
            _event_log_file.close()
        except Exception as e:
            try:
                logger.debug("Event log close failed: %s", e)
            except Exception:
                pass
        _event_log_file = None

def _atomic_write_text(path: Path, text: str) -> None:
    """Atomic-ish write: write temp then replace."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)

def _dummy_step_sleep_seconds() -> float:
    raw = os.environ.get("PHOTONTEST_GUI_DUMMY_STEP_SECONDS")
    if raw is None:
        return 0.2
    try:
        value = float(raw)
    except ValueError:
        return 0.2
    if value < 0 or not (value < float("inf")):
        return 0.2
    return value

def run_dummy_workload(spec_path: str, artifact_path: str):
    """Dummy workload that simulates phases with progress."""
    phases = [
        ("load_spec", 0, 5),
        ("load_data", 5, 15),
        ("compile", 15, 30),
        ("backtest", 30, 85),
        ("metrics", 85, 95),
        ("persist", 95, 100),
    ]
    emit(LogEvent(message=f"Worker started (dummy mode), spec={spec_path}"))
    step_sleep = _dummy_step_sleep_seconds()
    for phase, start_pct, end_pct in phases:
        emit(ProgressEvent(phase=phase, percent=start_pct, message=f"Starting {phase}"))
        steps = 5
        for i in range(steps):
            pct = start_pct + (end_pct - start_pct) * (i + 1) / steps
            time.sleep(step_sleep)
            emit(ProgressEvent(phase=phase, percent=pct, message=f"{phase} step {i+1}/{steps}"))
    # Write dummy result
    result_path = Path(artifact_path) / "result.json"
    dummy_result = {
        "run_id": Path(artifact_path).name,
        "portfolio_metrics": {"CAGR": 0.15, "Sharpe": 1.2, "MaxDD": -0.12},
        "strategy_metrics": [{"name": "DummyStrategy", "CAGR": 0.15}],
        "equity_curves": {"Combined": [100000, 100500, 101000, 101200]},
        "equity_dates": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        "drawdowns": {"Combined": [0.0, 0.0, -0.01, -0.005]},
        "trades": [{"symbol": "TEST", "pnl": 1200}],
    }
    _atomic_write_text(result_path, json.dumps(dummy_result, indent=2))
    emit(ResultEvent(success=True, artifact_path=artifact_path))

def run_backtest_workload(spec_path: str, artifact_path: str):
    """Real backtest workload using photontest adapter."""
    from ..domain.models import RunSpec, ResultModel
    from ..adapters.photontest_adapter import run_full_backtest
    emit(LogEvent(message=f"Worker started (backtest mode)"))
    # Load spec
    emit(ProgressEvent(phase="load_spec", percent=0, message="Loading spec..."))
    spec_json = Path(spec_path).read_text(encoding="utf-8")
    spec = RunSpec.from_json(spec_json)
    run_id = Path(artifact_path).name
    emit(LogEvent(message=f"Run ID: {run_id}, Portfolio: {spec.portfolio_name}"))
    # Run full backtest pipeline
    result = run_full_backtest(run_id, spec, emit_progress=emit, artifact_path=artifact_path)
    # Save result
    result_path = Path(artifact_path) / "result.json"
    _atomic_write_text(result_path, result.to_json())
    emit(ResultEvent(success=True, artifact_path=artifact_path))

def _rts_cell(value):
    """A JSON-safe table cell: NaN, NaT and infinities become null."""
    import math
    import pandas as pd
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value):
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rts_table(frame) -> dict:
    """A run_rts table as {columns, rows}, in executor order."""
    return {
        "columns": [str(column) for column in frame.columns],
        "rows": [[_rts_cell(v) for v in row] for row in frame.itertuples(index=False, name=None)],
    }


def _rts_result_model(run_id: str, origin_path: str, raw: list):
    """A Test's engine results as the ResultModel an ordinary backtest produces."""
    from types import SimpleNamespace
    from ..adapters.photontest_adapter import (
        calculate_metrics_safe, convert_to_result_model, normalize_engine_results,
    )
    from ..domain.models import RunSpec
    authority = next((r for r in raw if r.get("strategy_name") == "PORTFOLIO"), raw[0])
    capital = authority.get("realtest_start_equity") or authority.get("initial_capital")
    if not capital:
        raise ValueError("RTS Test result has no starting capital (realtest_start_equity or initial_capital)")
    capital = float(capital)
    dates = [str(d)[:10] for d in authority.get("bar_dates") or []]
    spec = RunSpec(
        portfolio_name=Path(origin_path).stem, data_source=origin_path,
        start_date=dates[0] if dates else "1900-01-01", end_date=dates[-1] if dates else "2100-01-01",
        initial_capital=capital,
    )
    strategies = [
        SimpleNamespace(name=r.get("strategy_name"), is_tracker=bool(r.get("is_tracker", False)))
        for r in raw if r.get("strategy_name") != "PORTFOLIO"
    ]
    # The engine returns a dict for one strategy; run_rts wraps it in a list.
    results = normalize_engine_results(raw[0] if len(raw) == 1 else raw, spec, None, strategies, {})
    metrics = calculate_metrics_safe(results, initial_capital=capital)
    model = convert_to_result_model(run_id, spec, results, metrics)
    from photontest.cli_results import after_tax_result, learn_result
    model.learn = learn_result(raw)
    model.after_tax = after_tax_result(raw)
    model.simulated_history = authority.get("simulated_history")
    if money := authority.get("currency"):
        model.currency = {key: money[key] for key in ("account", "symbols", "sources")}
    return model


def search_facts(trial_log: dict | None) -> dict:
    """What a run says about the search behind it: its ``tries`` in words, and the days its project sets aside."""
    from photontest.research.tries import tries_words
    facts = {}
    if trial_log and trial_log["registry_key"]:
        text, about = tries_words(trial_log)
        facts["tries"] = {**trial_log, "text": text, "about": about}
    if trial_log and trial_log.get("holdout_start"):
        facts["holdout"] = {key: trial_log[f"holdout_{key}"] for key in ("start", "opened", "opening", "viewed", "note")}
    return facts


def run_rts_workload(spec_path: str, artifact_path: str):
    """Authored RTS Test, Optimize, Scan or Orders through run_rts.

    Writes rts.json ({kind, tables, warnings, data_used, external_paths}, plus
    orders_text for Orders and the funding total for a Test; a Test with Learn items adds the
    table learn); a Test also writes result.json. Files the script saves with relative
    paths land in <artifact>/output; paths written elsewhere are only listed.
    """
    import warnings
    from photontest.engine.rust.dispatch import CoreFallbackWarning
    from photontest.realtest_execution import run_rts
    request = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    kind = request["kind"]
    mode = kind.removeprefix("rts_")
    artifact = Path(artifact_path)
    emit(ProgressEvent(phase="rts", percent=5, message=f"Running RTS {mode}..."))
    messages: list[str] = []

    def say(message, *_args, **_kwargs):  # at once: a fall back to the Python engine can compile for minutes
        if str(message) not in messages:
            messages.append(str(message))
            emit(LogEvent(level="warning", message=str(message)))
            if isinstance(message, CoreFallbackWarning):  # why this run is slow stands beside its progress, not only in the log
                emit(ProgressEvent(phase="rts", percent=5, message=str(message)))

    with warnings.catch_warnings():
        warnings.showwarning = say
        how = {"output_dir": request.get("output_dir") or artifact / "output",
               **{name: request[name] for name in ("include_pnl_attribution", "include_refused_entries") if name in request}}
        if request.get("follow"):
            from photontest.research import follow
            frozen = follow.read(Path(request["follow"]))
            result = follow.add(frozen, **how)
            follow.write(Path(request["follow"]), frozen)
        else:
            result = run_rts(request["origin_path"], mode=mode, source_text=request["source_text"], data=request.get("data"),
                             file_bindings=request.get("bindings") or None,
                             announce=lambda plan: emit(LogEvent(message=plan)), **how,
                             **{name: request[name] for name in ("engine_options", "open_holdout", "reopen") if name in request})
    for note in result.notes:
        if note not in messages:
            emit(LogEvent(message=note))
    if mode == "test":
        model = _rts_result_model(artifact.name, request["origin_path"], result.results)
        _atomic_write_text(artifact / "result.json", model.to_json())
    # A Test shows RealTest's results window: the Results row and the stats/Graphs history.
    # An Optimize shows its ranked tests before the script's own result list.
    frames = {name: result.tables[name] for name in sorted(result.tables, key=lambda name: name != "trials")
              if mode != "test" or name in ("testlist", "stats")}
    if "trials" in frames:
        from photontest.cli_results import shown_score
        frames["trials"] = frames["trials"].assign(score=frames["trials"]["score"].map(shown_score))
    envelope = {"kind": kind, "tables": {name: _rts_table(frame) for name, frame in frames.items()},
                "warnings": messages, "data_used": result.data_used,
                "engine_options": request.get("engine_options") or {},
                # What a later read of the same bars (trade chart, "Why?") needs besides the script.
                **{name: request[name] for name in ("data", "bindings") if request.get(name)},
                "core_path": result.core_path, "core_fallback": result.core_fallback}
    if mode == "test":
        from photontest.cli_results import learn_result
        if learn := learn_result(result.results):
            from photontest.learn.report import learn_table
            envelope["tables"]["learn"] = _rts_table(learn_table(learn))
        if model.after_tax:
            envelope["after_tax"] = model.after_tax
        if model.currency:
            envelope["currency"] = model.currency["account"]
    if result.optimize:
        envelope["optimize"] = result.optimize  # the ranked tests, as the command line and the agent tools show them
    if request.get("follow"):
        envelope["follow"] = {"unseen": frozen["unseen"], "lines": follow.say(frozen)}
    if result.notes:
        envelope["notes"] = list(result.notes)
    envelope.update(search_facts(result.trial_log))
    if mode == "test":
        # The run header names the data read and the Settings Funding total (as `-test` prints them).
        from photontest.cli import _funding_total
        envelope["funding"] = _funding_total(result.results)
        envelope["has_costs"] = result.has_costs
    output = (artifact / "output").resolve()
    envelope["external_paths"] = [str(path) for path in result.artifact_paths.values()
                                  if not Path(path).resolve().is_relative_to(output)]
    if mode == "orders":
        envelope["orders_text"] = Path(result.artifact_paths["OrdersText"]).read_text(encoding="utf-8")
    _atomic_write_text(artifact / "rts.json", json.dumps(envelope, allow_nan=False))
    emit(ProgressEvent(phase="persist", percent=100, message="Complete"))
    emit(ResultEvent(success=True, artifact_path=artifact_path))


def _run_request(spec_path: str, artifact_path: str, mode: str) -> int:
    """Run one request and return its exit code; events go to stdout."""
    _init_event_log(artifact_path)
    try:
        if mode == "dummy":
            run_dummy_workload(spec_path, artifact_path)
        elif mode == "backtest":
            run_backtest_workload(spec_path, artifact_path)
        elif mode == "rts":
            run_rts_workload(spec_path, artifact_path)
        else:
            emit(ErrorEvent(message=f"Unknown mode: {mode}"))
            return 1
    except Exception as e:
        emit(ErrorEvent(message=str(e), traceback=traceback.format_exc()))
        return 1
    finally:
        _close_event_log()
    return 0


def serve(token: str) -> None:
    """Long-lived worker: one JSON request {spec_path, artifact_path, mode} per stdin line.

    Each run prints its events exactly as a one-shot worker would, then the line
    ``<token> <exit code> [exit]``; ``exit`` means the worker stops after this run
    (memory limit), so the host starts a fresh one. Stdin EOF ends the worker.
    """
    import warnings
    from . import run_cache
    run_cache.enable()
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        # A fresh registry per run: warnings repeat as in a fresh process, and a
        # run's filter changes do not leak into the next run. The Rust fallback
        # warning keeps its own once-per-process memory; reset it too.
        from photontest.engine.rust import dispatch
        dispatch._warned_reasons.clear()
        with warnings.catch_warnings():
            code = _run_request(request["spec_path"], request["artifact_path"], request["mode"])
        # An idle worker holds only its caches: hand freed heap pages back to the system.
        from photontest.engine.session import release_live_temporaries
        release_live_temporaries()
        stop = run_cache.over_memory_limit()
        sys.stderr.flush()
        # The leading newline ends any unterminated line the run left behind.
        sys.stdout.write(f"\n{token} {code}{' exit' if stop else ''}\n")
        sys.stdout.flush()
        if stop:
            return


def main():
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(sys.argv[2])
        return
    if len(sys.argv) < 4:
        emit(ErrorEvent(message="Usage: worker_main.py <spec_path> <artifact_path> <mode>"))
        sys.exit(1)
    code = _run_request(sys.argv[1], sys.argv[2], sys.argv[3])
    if code:
        sys.exit(code)

if __name__ == "__main__":
    main()
