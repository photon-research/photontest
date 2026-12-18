"""In-memory step sessions (plan section 7).

A session repeats one full run as the data grows, but shortens its simulation:
before simulating it compares the new compiled program with the previous one
(``program_diff``), and when its stored loop snapshot lies before the earliest
row the simulation could see change, the simulation resumes from that snapshot
instead of bar 0, on the compiled core when the program allows. The internal
live preparation opt-in also reuses causal expression prefixes whose exact
prepared input rows are unchanged. Loading, indicators, compilation and results
keep the full-run path. Nothing is written to disk.

The session reaches the simulation through ``simulate``, which
``engine.run.run_backtest`` calls for its one simulation; a context variable
carries the active session, so full runs and sessions share one code path.

Live step inputs (``engine.step_inputs``: seed, fill corrections, account value)
act inside their own bar, so they are compared bar by bar instead of entering
the program digest: a snapshot stays usable while no input before its row
changed. A live cycle is one ``advance`` of an Orders run
(``engine.orders_mode``) with that cycle's inputs added.
"""
from __future__ import annotations

import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable

from photontest.engine.loop_snapshot import LoopSnapshot, ResumeRejected
from photontest.engine.program_diff import ProgramDigest, digest_program, first_changed_row
from photontest.engine.state_digest import state_digest
from photontest.engine.step_inputs import STEP_INPUT_OPTIONS, first_changed_input_row, resolve_step_inputs

__all__ = ["AdvanceReport", "StepSession", "simulate"]


def preparation_cache():
    """Internal live opt-in; ordinary runs retain the full preparation path."""
    advance = _ACTIVE.get()
    return None if advance is None else advance.expression_cache


def release_live_temporaries() -> None:
    """Release completed closure cycles and unused native heap pages."""
    import gc
    import ctypes

    gc.collect()
    if not sys.platform.startswith("linux"):
        return  # malloc_trim is glibc's; on Windows even ctypes.CDLL(None) raises
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):
        return
    trim(0)

# Options a session moves with the data end; the simulation never reads them.
_MOVING_OPTIONS = frozenset({"analysis_end", "end_date"})
# Options compared per bar (engine.step_inputs) rather than in the program digest.
_PER_BAR_OPTIONS = frozenset(STEP_INPUT_OPTIONS)

_ACTIVE: ContextVar["_Advance | None"] = ContextVar("photontest_step_session", default=None)


def simulate(run_simulation: Callable[..., Any], portfolio: Any, **kwargs: Any) -> Any:
    """Run the simulation, resuming and snapshotting when a session is active."""
    advance = _ACTIVE.get()
    if advance is None:
        return run_simulation(portfolio, **kwargs)
    return advance.simulate(run_simulation, portfolio, **kwargs)


@dataclass(frozen=True)
class AdvanceReport:
    bars: int | None  # bars in the new program, None when nothing was simulated
    previous_bars: int | None
    changed_row: int | None  # earliest program row that differs from the previous run
    changed_field: str | None
    resumed_from: int | None  # snapshot row the loop continued from
    fallback: str | None  # why the loop ran from the start, when it did
    seconds: float
    simulation_seconds: float
    core_path: str | None = None


@dataclass
class _Advance:
    session: "StepSession"
    simulated: bool = False
    digest: ProgramDigest | None = None
    input_rows: dict = field(default_factory=dict)
    snapshot: LoopSnapshot | None = None
    changed_row: int | None = None
    changed_field: str | None = None
    resumed_from: int | None = None
    fallback: str | None = None
    simulation_seconds: float = 0.0
    kept: list = field(default_factory=list)
    expression_cache: Any = None
    core_path: str | None = None

    def simulate(self, run_simulation: Callable[..., Any], portfolio: Any, **kwargs: Any) -> Any:
        if self.simulated:
            raise RuntimeError("a session run must simulate exactly once")
        self.simulated = True
        started = time.perf_counter()
        options = {
            key: value
            for key, value in (kwargs.get("options") or {}).items()
            if not key.startswith("_") and key not in _MOVING_OPTIONS
            and key not in _PER_BAR_OPTIONS and not callable(value)
        }
        self.digest = digest_program(portfolio, extras={"options": options})
        inputs = resolve_step_inputs(kwargs.get("options"), portfolio)
        self.input_rows = {} if inputs is None else inputs.rows
        reason = _ineligible(portfolio)
        resume = None
        previous, snapshot = self.session._digest, self.session._snapshot
        if reason is None and previous is not None and snapshot is not None:
            self.changed_row, self.changed_field = first_changed_row(previous, self.digest)
            # Bar t reads row t+1, so the state before bar k depends on row k.
            replay_from = min(self.changed_row, previous.n_bars) - 1
            # An input acts inside its bar, so the state before bar k depends on inputs before k.
            input_row = first_changed_input_row(self.session._input_rows, self.input_rows)
            if input_row is not None and input_row < replay_from:
                replay_from, self.changed_field = input_row, "step inputs"
            if snapshot.row <= replay_from:
                resume = snapshot
            else:
                reason = f"no snapshot at or before row {replay_from} ({self.changed_field})"
        elif reason is None:
            reason = "first run" if previous is None else "no snapshot"
        snapshot_row = None if _ineligible(portfolio) else _snapshot_row(portfolio)
        if resume is not None and snapshot_row is not None:
            snapshot_row = max(snapshot_row, int(resume.row))
        run_kwargs = dict(kwargs, snapshot_row=snapshot_row, snapshot_sink=self.kept.append)
        try:
            state = run_simulation(portfolio, resume=resume, **run_kwargs)
        except ResumeRejected as exc:
            resume, reason = None, str(exc)
            self.kept.clear()
            state = run_simulation(portfolio, **run_kwargs)
        self.core_path = getattr(state, "core_path", None)
        self.resumed_from = None if resume is None else int(resume.row)
        self.fallback = reason if resume is None else None
        self.snapshot = self.kept[-1] if self.kept else None
        self.simulation_seconds = time.perf_counter() - started
        return state


def _ineligible(portfolio: Any) -> str | None:
    for obj in getattr(portfolio, "strategy_objs", None) or ():
        if (callable(getattr(obj, "on_bar", None)) or callable(getattr(obj, "compile_targets", None))
                or getattr(obj, "python_order_hooks", False) is True):
            return "Python strategy hooks"
    return None


def _snapshot_row(portfolio: Any) -> int | None:
    """Before the bar preceding every clock's open period, and at most d - 2."""
    bars = len(portfolio.bar_dates)
    row = bars - 2
    plans = list(getattr(portfolio, "strategy_clock_plans", None) or ())
    plans.append(getattr(portfolio, "test_clock_plan", None))
    for plan in plans:
        starts = getattr(plan, "period_start_base_row", None)
        if starts is not None and len(starts) == bars and int(starts[-1]) >= 0:
            row = min(row, int(starts[-1]) - 1)
    return row if row >= int(portfolio.start_idx) else None


class StepSession:
    """Repeat a full run as data grows, resuming the simulation from memory.

    ``run(end)`` performs one full run with data ending at ``end`` (an engine
    ``run_backtest`` call or a managed ``run_full_backtest`` call) and returns its
    result. The session never changes what ``run`` computes, only how much work
    it repeats. ``reuse_preparation`` is an internal live opt-in; ordinary sessions
    retain the full preparation path.
    """

    def __init__(self, run: Callable[[Any], Any], *, reuse_preparation: bool = False) -> None:
        self._run = run
        self._expression_cache = None
        if reuse_preparation:
            from photontest.engine.window_cache import SessionExpressionCache
            self._expression_cache = SessionExpressionCache()
        self._digest: ProgramDigest | None = None
        self._input_rows: dict = {}
        self._snapshot: LoopSnapshot | None = None
        self.result: Any = None
        self.reports: list[AdvanceReport] = []

    def advance(self, end: Any = None) -> AdvanceReport:
        """Run with data ending at ``end``; the first call is an ordinary full run."""
        started = time.perf_counter()
        advance = _Advance(self)
        if self._expression_cache is not None:
            advance.expression_cache = self._expression_cache.fork()
        token = _ACTIVE.set(advance)
        try:
            result = self._run(end)
        finally:
            _ACTIVE.reset(token)
        previous = self._digest
        if advance.expression_cache is not None:
            advance.expression_cache.finish()
            self._expression_cache = advance.expression_cache
        if advance.simulated:
            self._digest, self._snapshot = advance.digest, advance.snapshot
            self._input_rows = advance.input_rows
            fallback = advance.fallback
        else:
            self._digest, self._snapshot = None, None
            self._input_rows = {}
            fallback = "no resumable simulation in this run"
        self.result = result
        report = AdvanceReport(
            bars=None if advance.digest is None else advance.digest.n_bars,
            previous_bars=None if previous is None else previous.n_bars,
            changed_row=advance.changed_row,
            changed_field=advance.changed_field,
            resumed_from=advance.resumed_from,
            fallback=fallback,
            seconds=time.perf_counter() - started,
            simulation_seconds=advance.simulation_seconds,
            core_path=advance.core_path,
        )
        self.reports.append(report)
        return report

    def verify(self, end: Any = None, *, digest: Callable[[Any], str] = state_digest) -> bool:
        """Run a plain full run on the same data end and compare it with the result.

        Only the result's digest is kept while the full run works, so peak memory
        stays at one working set. The session's snapshot stays valid either way.
        """
        expected = digest(self.result)
        self.result = None
        self.result = self._run(end)
        return digest(self.result) == expected
