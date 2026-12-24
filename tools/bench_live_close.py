"""Time a weights book's live close event, offline, on the stub broker (no network; temporary files only).

    python tools/bench_live_close.py [--symbols=500] [--years=10] [--leaves=4] [--trackers] [--events=10]
                                     [--last=2026-12-02] [--capital=10000000] [--pre-close-minutes=13] [--json=FILE]

The book is ``tools/bench_weight_book.py``'s (textbook leaves in close_to_close, day and overnight slots, a
vol_target on the close-to-close nodes, a hedge and an interval cap) on its seeded random-walk panel, relabelled on
the XNYS sessions up to ``--last``. It runs as a live deployment on the close route: ``pt.weights`` in a book module
file, a panel provider with the Alpaca forming row and a forming contract, ``pre_open`` and ``pre_close``
(``--pre-close-minutes``, 13 by default) triggers, ``core: rust``, the PhotonOMS-style adapter on an auction stub
(the wiring of ``tests/test_live_close_settlement.py``). The runtime activates it itself at the first event (version archive,
history read, the activation checks, the Rust warm-up) on an empty account.

One setup session, then the last ``--events`` sessions: each runs its ``pre_open`` event (the panel file holds the
sessions before it; its MOO orders fill at the open) and its close event at close - 13:00 (15:47, 12:47 on a half
day; ``--pre-close-minutes`` sets another lead) on the real live path: the panel read, the forming row from a fake
Alpaca snapshot endpoint, the provisional Rust step with the column, the close planning and the MOC orders sent; the MOC orders fill at the final close. The
batch's clock runs at wall speed from the event's start, so a slow event meets its real deadlines (F, the entry
freeze, makes it exit-only).

Per close event: ``data`` (panel read and forming fetch), ``columns`` (the column providers: the fold and its
look-ahead checks; ``fold`` the full-history fold alone), ``rust`` (the native core call), ``step`` (the whole
provisional engine step: columns, Rust, lowering and result assembly), ``plan`` (step end to the frozen plan),
``send`` (frozen plan to the last order sent), ``calendar`` (the event's time in ``ProductionSessionCalendar.resolve``,
which the adapter calls for each order), ``freeze`` (forming data ready to the frozen plan: the window's budget is
30 s, D to F), ``after_data`` (forming data ready to the last order sent; D to M is 50 s), ``total`` (event start
to the last order sent) and ``slack`` (the frozen plan to the entry freeze F: the window left; an earlier decision
widens it); the open event's time and the peak memory too; the p50 and p95 over the events (a half day
is marked). Measures only; it never fails on a number. Another book: ``bench(args, frame, "module:NAME", options)``
with its own bars (XNYS sessions).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import resource
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

STEP = re.compile(r"step end (\S+)")
NY = "America/New_York"
MODULE = "bench_live_close_book"
COLUMNS = ("data", "columns", "fold", "rust", "step", "plan", "send", "calendar", "freeze", "after_data", "total",
           "slack")


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def xnys_sessions(last: str, count: int):
    """The last ``count`` XNYS sessions up to ``last``: naive dates and their closes (UTC)."""
    import pandas as pd
    import pandas_market_calendars as mcal

    end = pd.Timestamp(last)
    hours = mcal.get_calendar("XNYS").schedule(start_date=end - pd.Timedelta(days=int(count * 1.5) + 30),
                                               end_date=end).iloc[-count:]
    return pd.DatetimeIndex(hours.index), pd.DatetimeIndex(hours["market_close"])


def synthetic(symbols: int, dates):
    """``bench_weight_book.panel`` on ``dates``."""
    from tools.bench_weight_book import panel

    frame = panel(symbols, len(dates))
    frame.index = frame.index.set_levels(dates, level=0)
    return frame


def forming_rows(frame):
    """Each session's forming row (its bar at 15:47): the final row with the close nudged inside the bar's range and
    less volume."""
    import numpy as np

    rng = np.random.default_rng(20261219)
    forming = frame.copy()
    nudged = forming["C"].to_numpy() * (1 + rng.normal(0.0, 0.002, size=len(forming)))
    forming["C"] = np.clip(nudged, forming["L"].to_numpy(), forming["H"].to_numpy())
    forming["V"] = forming["V"] * 0.9
    return forming


def write_panel(frame, path: Path, through) -> None:
    """The daily job's panel file: completed sessions through ``through``, lowercase OHLCV."""
    rows = frame[frame.index.get_level_values(0) <= through]
    rows.rename(columns={"O": "open", "H": "high", "L": "low", "C": "close", "V": "volume"}).to_parquet(path)


class Snapshots:
    """A fake Alpaca ``/v2/stocks/snapshots``: each symbol's forming row of ``session``, last trade a second ago."""

    def __init__(self, forming, clock):
        self.forming = forming
        self.clock = clock
        self.session = None

    def get(self, url, headers=None, params=None, timeout=None):
        import httpx
        import pandas as pd

        now = pd.Timestamp(self.clock())
        day = self.forming.xs(self.session, level=0)
        stamp = pd.Timestamp(self.session).tz_localize(NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        trade = (now - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        minute = (now - pd.Timedelta(seconds=60)).floor("min").strftime("%Y-%m-%dT%H:%M:%SZ")
        body = {}
        for symbol in params["symbols"].split(","):
            if symbol in day.index:
                row = day.loc[symbol]
                body[symbol] = {"dailyBar": {"t": stamp, "o": float(row.O), "h": float(row.H), "l": float(row.L),
                                             "c": float(row.C), "v": float(row.V)},
                                "minuteBar": {"t": minute}, "latestTrade": {"t": trade}}
        return httpx.Response(200, request=httpx.Request("GET", url), json=body)


class Marks(logging.Handler):
    """The wall time of each ``step end <name>`` journal line (the last one per name)."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.end: dict[str, float] = {}

    def emit(self, record):
        match = STEP.match(record.getMessage())
        if match:
            self.end[match.group(1)] = time.perf_counter()


@contextmanager
def live_world(args, tmp: Path, frame, book: str, extra_options=None):
    """The deployment of the weights book ``book`` ("module:NAME", importable and trusted) on ``frame`` (daily bars
    on XNYS sessions, (date, symbol) index, O H L C V) on the stub broker, before its first event (the runtime
    activates it there). ``extra_options`` join the run options (an account's leverage, say)."""
    import httpx
    import pandas as pd
    import pytest

    import photon_rust_core
    import photontest as pt
    import photontest.feature_providers as feature_providers
    import photontest.tree._book as tree_book
    from photontest_live.domain.models import Deployment
    from photontest_live.engine_cycle import EngineCycle
    from photontest_live.marketdata import providers as providers_module
    from photontest_live.scheduled_batch import BatchEvent, BatchPlan
    from photontest_live.scheduled_broker_adapter import ScheduledBrokerAdapter, ScheduledBrokerAdapterConfig
    from photontest_live.scheduled_exit_policy import ExitCoverageCapabilities, ParentResolution
    from photontest_live.scheduled_runtime import ScheduledSnapshotProvider, _RuntimeEngineEvaluator, _engine_options
    from photontest_live.scheduler.session_calendar import ProductionSessionCalendar
    from photontest_live.store.scheduled_batch_store import ScheduledBatchStore
    from tests.scheduled_account_test_factory import StubFillHandler, build_test_account
    from tests.test_live_close_dispatch import AuctionStub
    from tests.test_live_fault_scenarios import IDENTITY

    import pandas_market_calendars as mcal

    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    hours = mcal.get_calendar("XNYS").schedule(start_date=dates[0], end_date=dates[-1])
    if not pd.DatetimeIndex(hours.index).equals(dates):
        raise SystemExit("the bars' dates must be exactly the XNYS sessions from the first to the last")
    closes = pd.DatetimeIndex(hours["market_close"])
    forming = forming_rows(frame)
    symbols = sorted(set(frame.index.get_level_values(1)))
    panel_path, pit_path = tmp / "panel.parquet", tmp / "pit.parquet"
    pd.DataFrame({"unused": [0.0]}, index=pd.MultiIndex.from_tuples(
        [(dates[0], symbols[0])], names=["date", "symbol"])).to_parquet(pit_path)
    patch = pytest.MonkeyPatch()
    w = SimpleNamespace(base=None, started=0.0, frame=frame, dates=dates, closes=closes, symbols=symbols,
                        panel_path=panel_path, folds=[], columns=[0.0], rust=[0.0], calendar=[0.0], step=[0.0, 0.0],
                        plans=[], submits=[], BatchEvent=BatchEvent, minutes=args.pre_close_minutes)
    try:
        patch.setenv("PHOTONTEST_TRUSTED_COLUMN_MODULES", ",".join(
            item for item in (os.environ.get("PHOTONTEST_TRUSTED_COLUMN_MODULES"), book.split(":")[0]) if item))
        for key, value in {"ALPACA_API_KEY": "bench", "ALPACA_API_SECRET": "bench",
                           "ALPACA_DATA_URL": "https://data.example.invalid/", "ALPACA_DATA_FEED": "sip"}.items():
            patch.setenv(key, value)
        locks = tmp / "account-locks"
        locks.mkdir()
        patch.setenv("PHOTONTEST_LIVE_ACCOUNT_LOCK_DIR", str(locks))

        def clock():
            """The event's clock: its start plus the wall time since (deadlines are met at real speed)."""
            elapsed = pd.Timedelta(seconds=time.perf_counter() - w.started)
            return (pd.Timestamp(w.base) + elapsed).floor("us").to_pydatetime()

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock().astimezone(tz)

        w.clock = clock
        w.snapshots = Snapshots(forming, clock)
        patch.setattr(httpx, "get", w.snapshots.get)
        patch.setattr(providers_module, "_utcnow", clock)
        patch.setattr("photontest_live.scheduled_broker_adapter.datetime", Clock)
        patch.setattr("photontest_live.brokers.stub.datetime", Clock)

        def timed(target, attribute, into):
            """Add the wall time of each call of ``target.attribute`` to ``into``."""
            original = getattr(target, attribute)

            def call(*a, **k):
                started = time.perf_counter()
                try:
                    return original(*a, **k)
                finally:
                    into(started, time.perf_counter())

            patch.setattr(target, attribute, call)

        def add(cell):
            def into(started, ended):
                cell[0] += ended - started
            return into

        # Where the step's time goes: the column providers (the fold and its checks), the fold, the native core.
        timed(feature_providers, "compute_feature_providers", add(w.columns))
        timed(tree_book, "_fold", lambda started, ended: w.folds.append(ended - started))
        timed(photon_rust_core, "run_backtest", add(w.rust))
        timed(ProductionSessionCalendar, "resolve", add(w.calendar))  # the venue session, looked up per order

        def step_marks(started, ended):  # the close event's provisional step has no journal line of its own
            w.step[:] = [started, ended]

        timed(EngineCycle, "step", step_marks)

        strategies, columns = pt.weights("Book", book, trackers=args.trackers)
        strategies = tuple(strategies)
        identity = replace(IDENTITY, broker="photonoms", instrument_family="equities")
        marketdata = {"provider": "panel", "path": str(panel_path), "forming": "alpaca",
                      "forming_contract": {"pit_path": str(pit_path), "pit_columns": []}}
        dep = Deployment.create(
            name="bench", portfolio_ref="portfolio", broker_ref="stub", account_ref="stub_account",
            schedule_rule={"venue": "NYSE", "triggers": ["pre_open", "pre_close"],
                           "pre_close_minutes": args.pre_close_minutes},
            execution_policy={"marketdata": marketdata}, risk_policy={"symbols": symbols},
            portfolio_options={"data_start": dates[0].date().isoformat(), "core": "rust"})
        options = dict(_engine_options(dep), allocator_mode="realtest", selector_mode="realtest",
                       feature_providers=columns, **dict(extra_options or {}))
        w.stub = AuctionStub(initial_equity=args.capital)
        w.stub.identity_broker = "photonoms"

        def sent(started, ended):
            w.submits.append(ended)

        timed(w.stub, "submit_order", sent)
        w.store = ScheduledBatchStore(tmp / "scheduled.sqlite3")
        record = w.store.record

        def recorded(item):
            record(item)
            if isinstance(item, BatchPlan):
                w.plans.append(time.perf_counter())

        w.store.record = recorded
        adapter = ScheduledBrokerAdapter(w.stub, ScheduledBrokerAdapterConfig(
            expected_identity=identity, native_reduce_only=True, symbol_by_client_id=w.store.request_symbol))
        source = ScheduledSnapshotProvider(deployment=dep, strategies=strategies, data_dir=tmp, broker=adapter,
                                           portfolio_options=options)
        account_ref: dict = {}

        def protection_pass():
            # As production's fill handler (PostFillExitAttacher) does on a fill: it only runs the batch's
            # protection pass (no polling thread here), so open fills reach the owner rows as in production.
            reason = account_ref["account"].protection_pass_locked()
            return ParentResolution(complete=True, safe=not reason)

        runtime = _RuntimeEngineEvaluator(deployment=dep, strategies=strategies, options=options, snapshot=source,
                                          broker=adapter, store=w.store, account_ref=account_ref)
        evaluator = runtime._evaluator

        def clocked(*a, **k):
            made = evaluator(*a, **k)
            made._clock = clock
            return made

        patch.setattr(runtime, "_evaluator", clocked)
        w.runtime = runtime
        w.batch = build_test_account(deployment_id=dep.deployment_id, expected_account=identity, broker=adapter,
                                     evaluate=runtime, persistence=w.store, utcnow=clock,
                                     allow_fill_driven_exits=True,
                                     exit_capabilities=ExitCoverageCapabilities(stop=True, target=True),
                                     fill_handler=StubFillHandler(resolve_all=protection_pass))
        account_ref["account"] = w.batch
        yield w
        w.store.close()
    finally:
        patch.undo()


def fill_all(w, prices) -> int:
    """Every resting order fills at ``prices`` (symbol -> price); returns how many filled."""
    orders = w.stub.list_open_orders()
    for order in orders:
        w.stub.set_price(order.symbol, float(prices[order.symbol]))
        w.stub.trigger_fill(order.broker_order_id)
    return len(orders)


def run_event(w, event_id, day, boundary, at):
    w.base, w.started = at, time.perf_counter()
    return w.batch.execute(w.BatchEvent(event_id, due_key=at.isoformat(), session_id=day.date().isoformat(),
                                        execution_boundary=boundary, asof_ts=at))


def run_day(w, k, marks):
    """Session ``-k``: its pre_open event, the fills at the open, its close event (timed), the fills at the close."""
    import pandas as pd

    day, close_at = w.dates[-k], pd.Timestamp(w.closes[-k]).tz_convert("UTC")
    write_panel(w.frame, w.panel_path, w.dates[-k - 1])  # the nightly job wrote the session before
    w.snapshots.session = day
    prices = w.frame.xs(day, level=0)
    for symbol, price in prices["O"].items():
        w.stub.set_price(symbol, float(price))
    started = time.perf_counter()
    opened = run_event(w, f"o{day.date()}", day, "open",
                       pd.Timestamp(day).tz_localize(NY).replace(hour=9, minute=20).tz_convert("UTC").to_pydatetime())
    open_seconds = time.perf_counter() - started
    open_orders = fill_all(w, prices["O"])
    marks.end.clear()
    w.folds.clear()
    w.columns[0] = w.rust[0] = w.calendar[0] = 0.0
    w.step[:] = [0.0, 0.0]
    w.plans.clear()
    w.submits.clear()
    started = time.perf_counter()
    event_at = close_at - pd.Timedelta(minutes=w.minutes)
    result = run_event(w, f"c{day.date()}", day, "close", event_at.to_pydatetime())
    ended = time.perf_counter()
    frozen = w.plans[-1] if w.plans else ended
    last_sent = max((stamp for stamp in w.submits if stamp >= frozen), default=frozen)
    data_end = marks.end.get("engine_market_data", started)
    step_end = w.step[1] if w.step[1] >= started else data_end
    evaluator = w.runtime.evaluator
    plan = evaluator.close_legs(f"c{day.date()}") if evaluator is not None else None
    times = dict((plan or {}).get("times") or {})
    freeze_at = (pd.Timestamp(times["F"]) - event_at).total_seconds() if "F" in times else 0.0
    row = {"day": str(day.date()), "half_day": close_at.tz_convert(NY).hour < 16, "outcome": result.outcome.value,
           "data": data_end - started, "columns": w.columns[0], "fold": max(w.folds, default=0.0), "rust": w.rust[0],
           "calendar": w.calendar[0],
           "step": step_end - w.step[0] if w.step[1] >= started else 0.0, "plan": frozen - step_end,
           "send": last_sent - frozen, "freeze": frozen - data_end, "after_data": last_sent - data_end,
           "total": last_sent - started, "slack": freeze_at - (frozen - started), "event": ended - started,
           "times": times, "decision_end": (getattr(evaluator, "forming", None) or {}).get("decision_end"),
           "close_orders": len(w.submits),
           "close_legs": len((plan or {}).get("symbols") or {}), "open_seconds": open_seconds,
           "open_orders": open_orders, "open_outcome": opened.outcome.value, "reasons": list(result.reasons),
           "open_reasons": list(opened.reasons), "peak_mb": round(_peak_mb(), 1)}
    fill_all(w, prices["C"])  # 16:00: the close orders fill at the final close
    return row


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))] if ordered else 0.0


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--symbols", type=int, default=500)
    parser.add_argument("--years", type=float, default=10.0)
    parser.add_argument("--leaves", type=int, default=4)
    parser.add_argument("--trackers", action="store_true", help="one tracker per node beside the sleeve")
    parser.add_argument("--events", type=int, default=10, help="timed close events: the last sessions to --last")
    parser.add_argument("--last", default="2026-12-02",
                        help="the last session (the default's 10 sessions include the 2026-11-27 half day)")
    parser.add_argument("--capital", type=float, default=10_000_000.0)
    parser.add_argument("--pre-close-minutes", type=int, default=13,
                        help="the close event's lead (13: 15:47; more: an earlier close decision, at most 30)")
    parser.add_argument("--json", default=None)
    return parser


def bench(args, frame, book: str, extra_options=None, label: str = "") -> dict:
    """Run the setup session and ``args.events`` timed close events of ``book`` on ``frame`` (``live_world``); print
    one line per event and the p50 and p95; write ``args.json`` if set. Returns the rows and the summary."""
    marks = Marks()
    root = logging.getLogger()
    root.addHandler(marks)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "photontest", "photontest_live"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for steps in ("photontest_live.engine_cycle", "photontest_live.scheduled_batch"):
        logging.getLogger(steps).setLevel(logging.INFO)
    symbols = frame.index.get_level_values(1).nunique()
    sessions = frame.index.get_level_values(0).nunique()
    print(f"host {platform.node()}  cpus {os.cpu_count()}  load {os.getloadavg()[0]:.1f}  {label or book}  "
          f"symbols {symbols}  sessions {sessions}  trackers {args.trackers}  events {args.events}  "
          f"RAYON_NUM_THREADS {os.environ.get('RAYON_NUM_THREADS', '-')}", flush=True)
    rows: list[dict] = []
    try:
        with tempfile.TemporaryDirectory(prefix="bench_live_close_") as folder, \
                live_world(args, Path(folder), frame, book, extra_options) as w:
            for k in range(args.events + 1, 0, -1):
                row = run_day(w, k, marks)
                setup = k == args.events + 1
                if setup and "engine_activation_failed" in row["open_reasons"] + row["reasons"]:
                    raise SystemExit("the deployment did not activate (engine_activation_failed); the journal's "
                                     "'engine event preparation failed' traceback says why")
                if not setup:
                    rows.append(row)
                print(f"{row['day']}{' half ' if row['half_day'] else ' setup' if setup else '      '} "
                      f"{row['outcome']:9s} " + " ".join(f"{key} {row[key]:6.2f}" for key in COLUMNS)
                      + f" | open {row['open_seconds']:.2f} s, {row['open_orders']} orders; close {row['close_legs']} "
                      f"legs, {row['close_orders']} orders; peak {row['peak_mb']:.0f} MB"
                      + (f"; reasons {','.join(row['reasons'])[:160]}" if row["reasons"] else ""), flush=True)
    finally:
        root.removeHandler(marks)
    summary = {key: {"p50": round(statistics.median(r[key] for r in rows), 3),
                     "p95": round(quantile([r[key] for r in rows], 0.95), 3)} for key in COLUMNS} if rows else {}
    for stat in ("p50", "p95"):
        print(f"{stat}                     " + " ".join(f"{key} {summary[key][stat]:6.2f}" for key in COLUMNS))
    out = {"book": label or book, "symbols": symbols, "sessions": sessions, "trackers": args.trackers,
           "rayon_threads": os.environ.get("RAYON_NUM_THREADS"), "host": platform.node(), "rows": rows,
           "summary": summary}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2)
    return out


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    dates, _ = xnys_sessions(args.last, int(round(args.years * 252)) + args.events + 1)
    frame = synthetic(args.symbols, dates)
    with tempfile.TemporaryDirectory(prefix="bench_live_close_code_") as code:
        # The book as a user writes it: a module file the deployment's version archives and runs from.
        (Path(code) / f"{MODULE}.py").write_text(
            "from photontest import tree as t\n"
            "from tools.bench_weight_book import build_book\n\n"
            f"BOOK = t.column(build_book({int(args.leaves)}))\n", encoding="utf-8")
        sys.path.insert(0, code)
        try:
            bench(args, frame, f"{MODULE}:BOOK", label=f"synthetic book, {args.leaves} leaves")
        finally:
            sys.path.remove(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
