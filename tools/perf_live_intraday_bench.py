"""Speed and memory of a big live 1-minute equity book, offline (no network, no data files).

    python tools/perf_live_intraday_bench.py [--symbols=900] [--sessions=2] [--events=10] [--core=python]
    python tools/perf_live_intraday_bench.py --backtest [--symbols=900] [--sessions=20]

Builds a seeded random-walk minute tape of --symbols stocks over the last --sessions XNYS sessions up to
2026-12-16. A fake ``httpx.get`` serves it as Alpaca pages of 10,000 bars, so the real Alpaca provider,
snapshot builder and grid window run (W1-2 row 2.1). The live wiring is the one of
tests/test_live_intraday_equity_e2e_1216.py: the scheduled batch, the engine cycle and its evaluator, the
broker adapter and the stub broker (photonoms equities identity, resting stops). One long sleeve (Rust
accepts it) holds up to 50 names with a stop that moves every bar, so each event re-prices one stop per
held symbol.

The cold read (activation: every bar before the last session), the warm-up, then --events one-minute
events of the last session. Per event it prints the journal's step times (``log_step`` lines: fetch
through the fake provider apart from engine_step, engine_reconcile, cycle_checkpoint_save), the time in
CycleLog.latest_session, the writer lock hold, the broker calls by kind (stop re-prices apart) and the
peak RSS. The summary gives the median of each. --backtest runs one Rust backtest of the whole tape
instead. Writes only to a temporary folder.
"""
from __future__ import annotations

import argparse
import logging
import re
import resource
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

NY = "America/New_York"
LAST_SESSION = "2026-12-16"
CAPITAL = 1_000_000
MINUTE = pd.Timedelta(minutes=1)
PAGE = 10_000
STEP_END = re.compile(r"step end (\S+) ([0-9.]+)s")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sessions(count: int) -> pd.DataFrame:
    import pandas_market_calendars as mcal

    end = pd.Timestamp(LAST_SESSION)
    hours = mcal.get_calendar("XNYS").schedule(start_date=end - pd.Timedelta(days=2 * count + 10), end_date=end)
    return hours.iloc[-count:]


class Tape:
    """The minute bars per symbol (numpy arrays) and the fake Alpaca endpoint that pages them."""

    def __init__(self, symbols: int, hours: pd.DataFrame):
        stamps = np.concatenate([pd.date_range(row.market_open, row.market_close - MINUTE, freq="min").as_unit("ns").asi8
                                 for row in hours.itertuples()])
        rng = np.random.default_rng(20261217)
        self.symbols = [f"S{i:04d}" for i in range(symbols)]
        self.row = {symbol: i for i, symbol in enumerate(self.symbols)}
        self.stamps = stamps
        steps = rng.normal(0.0, 0.0008, size=(symbols, len(stamps)))
        close = 50.0 * np.exp(np.cumsum(steps, axis=1)) * rng.uniform(0.5, 4.0, size=(symbols, 1))
        spread = np.abs(rng.normal(0.0, 0.0005, size=close.shape))
        self.open = np.round(np.concatenate([close[:, :1], close[:, :-1]], axis=1), 2)
        self.close = np.round(close, 2)
        self.high = np.round(np.maximum(self.open, self.close) * (1 + spread), 2)
        self.low = np.round(np.minimum(self.open, self.close) * (1 - spread), 2)
        self.volume = rng.integers(100, 50_000, size=close.shape)
        self.pages = 0
        self.seconds = 0.0

    def rows(self) -> int:
        return len(self.symbols) * len(self.stamps)

    def frame(self) -> pd.DataFrame:
        """The whole tape as an engine panel (the backtest)."""
        dates = pd.DatetimeIndex(self.stamps.astype("datetime64[ns]")).tz_localize("UTC").tz_convert(NY)
        index = pd.MultiIndex.from_product([dates, self.symbols], names=["date", "symbol"])
        return pd.DataFrame({"O": self.open.T.ravel(), "H": self.high.T.ravel(), "L": self.low.T.ravel(),
                             "C": self.close.T.ravel(), "V": self.volume.T.ravel().astype(float)}, index=index)

    def bar(self, symbol: int, at: pd.Timestamp) -> tuple[float, float, float, float]:
        j = int(np.searchsorted(self.stamps, at.as_unit("ns").value))
        return self.open[symbol, j], self.high[symbol, j], self.low[symbol, j], self.close[symbol, j]

    def get(self, url, headers=None, params=None, timeout=None):
        started = time.perf_counter()
        start = pd.Timestamp(params["start"]).as_unit("ns").value
        end = pd.Timestamp(params["end"]).as_unit("ns").value
        lo, hi = np.searchsorted(self.stamps, start), np.searchsorted(self.stamps, end, side="right")
        names = params["symbols"].split(",")
        first, offset = (0, lo)
        if params.get("page_token"):
            first, offset = map(int, params["page_token"].split(":"))
        bars, left, token = {}, PAGE, None
        for k in range(first, len(names)):
            i = self.row[names[k]]
            begin = offset if k == first else lo
            stop = min(hi, begin + left)
            stamps = pd.DatetimeIndex(self.stamps[begin:stop].astype("datetime64[ns]")).tz_localize("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            if stop > begin:
                bars[names[k]] = [{"t": t, "o": o, "h": h, "l": lw, "c": c, "v": int(v), "n": 1, "vw": c}
                                  for t, o, h, lw, c, v in zip(stamps, self.open[i, begin:stop],
                                                               self.high[i, begin:stop], self.low[i, begin:stop],
                                                               self.close[i, begin:stop], self.volume[i, begin:stop])]
            left -= stop - begin
            if stop < hi:
                token = f"{k}:{stop}"
                break
            if left == 0 and k + 1 < len(names):
                token = f"{k + 1}:{lo}"
                break
        self.pages += 1
        response = httpx.Response(200, request=httpx.Request("GET", url),
                                  json={"bars": bars, "next_page_token": token})
        self.seconds += time.perf_counter() - started
        return response


class StepTimes(logging.Handler):
    """Collects the journal's ``step end <name> <seconds>s`` lines."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.times: dict[str, float] = defaultdict(float)

    def emit(self, record):
        match = STEP_END.match(record.getMessage())
        if match:
            self.times[match.group(1)] += float(match.group(2))


def strategy(symbols):
    import photontest as pt

    return pt.AdvancedStrategy(
        # Entries on the last session only (the warmed book starts flat, as the broker does); the stop reads the
        # bar's low, so it moves every bar and live re-prices the broker stop of every held name each event.
        name="Bench", side="long", symbols=list(symbols),
        entry_setup=f"BarDate >= {LAST_SESSION.replace('-', '')} and C > MA(C, 20) and C[1] <= MA(C, 20)[1]",
        setup_score="C / MA(C, 20)", entry_time="next_open", exit_stop="L * 0.998",
        exit_rule="BarsHeld >= 60", max_positions=50, qty_type="percent", quantity=0.02)


def backtest(tape: Tape) -> int:
    import photontest as pt

    data = tape.frame()
    print(f"backtest panel {len(data)} rows, peak RSS {rss_mb():.0f} MB")
    options = {"core": "rust_only", "timeframe": "1m", "calendar": "XNYS", "timezone": NY, "bar_label": "start"}
    started = time.perf_counter()
    result = pt.run_backtest_advanced_fast([strategy(tape.symbols)], data, CAPITAL, options=options)
    seconds = time.perf_counter() - started
    rows = result if isinstance(result, list) else [result]
    paths = {row.get("core_path") for row in rows}
    trades = sum(len(row.get("trades") or []) for row in rows)
    print(f"backtest rust: {seconds:.2f} s, {trades} trades, core {paths}, peak RSS {rss_mb():.0f} MB")
    return 0


@contextmanager
def live_world(tape: Tape, hours: pd.DataFrame, core: str, tmp: Path):
    """The e2e wiring (tests/test_live_intraday_equity_e2e_1216.py:107-128) on the real Alpaca snapshot path."""
    from photontest_live.cycle_log import CycleLog
    from photontest_live.domain.models import Deployment
    from photontest_live.engine_cycle import EngineCycle, SnapshotBars
    from photontest_live.marketdata import snapshot as snapshot_module
    from photontest_live.scheduled_batch_writer import DeploymentWriterLock
    from photontest_live.scheduled_broker_adapter import ScheduledBrokerAdapter, ScheduledBrokerAdapterConfig
    from photontest_live.scheduled_runtime import ScheduledSnapshotProvider, _RuntimeEngineEvaluator, _engine_options
    from photontest_live.store.scheduled_batch_store import ScheduledBatchStore
    from photontest_live.scheduled_batch import BatchEvent
    from photontest_live.scheduled_exit_policy import ExitCoverageCapabilities, ParentResolution
    from tests.scheduled_account_test_factory import StubFillHandler, build_test_account
    from tests.test_live_fault_scenarios import IDENTITY
    from photontest_live.brokers.stub import StubBroker
    from tests.test_live_kept_orders_1216 import AuctionStub
    from dataclasses import replace

    patch = pytest.MonkeyPatch()
    try:
        for key, value in {"ALPACA_API_KEY": "bench", "ALPACA_API_SECRET": "bench",
                           "ALPACA_DATA_URL": "https://data.example.invalid/", "ALPACA_DATA_FEED": "iex"}.items():
            patch.setenv(key, value)
        locks = tmp / "account-locks"
        locks.mkdir()
        patch.setenv("PHOTONTEST_LIVE_ACCOUNT_LOCK_DIR", str(locks))
        patch.setattr(httpx, "get", tape.get)
        patch.setattr(snapshot_module.time, "sleep", lambda seconds: None)
        last = hours.index[-1]
        w = SimpleNamespace(clock=hours.market_open.iloc[-1].to_pydatetime() - pd.Timedelta(minutes=15))

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return w.clock.astimezone(tz)

        patch.setattr("photontest_live.scheduled_broker_adapter.datetime", Clock)
        patch.setattr("photontest_live.brokers.stub.datetime", Clock)
        identity = replace(IDENTITY, broker="photonoms", instrument_family="equities")
        dep = Deployment.create(
            name="bench", portfolio_ref="portfolio", broker_ref="stub", account_ref="stub_account",
            schedule_rule={"venue": "NYSE", "triggers": ["intraday"], "interval_minutes": 1},
            execution_policy={"marketdata": {"provider": "alpaca", "timeframe": "1m",
                                             "max_snapshot_rows": tape.rows() + 1}},
            risk_policy={"symbols": tape.symbols},
            portfolio_options={"data_start": hours.index[0].date().isoformat(), "core": core})
        options = dict(_engine_options(dep), allocator_mode="realtest", selector_mode="realtest")
        strategies = (strategy(tape.symbols),)
        class DrivenStub(AuctionStub):
            """Orders rest until the bench fills them from the tape (the e2e test's DrivenAuctionStub)."""

            def submit_order(self, client_order_id, symbol, side, quantity, order_type, **kwargs):
                self.calls.append(("submit", client_order_id[:4], symbol, side.value, quantity, order_type.value))
                return StubBroker.submit_order(self, client_order_id, symbol, side, quantity, order_type, **kwargs)

        w.stub = DrivenStub(initial_equity=CAPITAL, fill_mode="manual")
        w.store = ScheduledBatchStore(tmp / "scheduled.sqlite3")
        w.adapter = ScheduledBrokerAdapter(w.stub, ScheduledBrokerAdapterConfig(
            expected_identity=identity, native_reduce_only=True, symbol_by_client_id=w.store.request_symbol))
        source = ScheduledSnapshotProvider(deployment=dep, strategies=strategies, data_dir=tmp,
                                           broker=w.adapter, portfolio_options=options)
        for i, symbol in enumerate(tape.symbols):
            w.stub.set_price(symbol, float(tape.close[i, 0]))
        account = w.adapter.read_account()
        started = time.perf_counter()
        opening = BatchEvent("activation", session_id=last.date().isoformat(), asof_ts=w.clock)
        history, _ = SnapshotBars(source, tape.symbols, timeframe="1m")(opening, account)
        w.cold_read = time.perf_counter() - started
        w.cold_rows = len(history)
        started = time.perf_counter()
        w.cycle = EngineCycle(strategies=strategies, initial_capital=CAPITAL, options=options, history=history,
                              log=CycleLog(tmp / "engine.jsonl"), engine_release="bench", portfolio_version="v1")
        del history
        account_ref = {}
        runtime = _RuntimeEngineEvaluator(deployment=dep, strategies=strategies, options=options, snapshot=source,
                                          broker=w.adapter, store=w.store, account_ref=account_ref)
        runtime.cycle = w.cycle
        runtime.evaluator = runtime._evaluator(w.cycle, tape.symbols, ())
        runtime.evaluator._clock = lambda: w.clock
        w.cycle.warm()
        w.warm = time.perf_counter() - started
        runtime.version = SimpleNamespace(ref="v1", owner_rule_hashes={s.name: s.name for s in strategies})
        w.hold = []

        class TimedLock(DeploymentWriterLock):
            @contextmanager
            def acquire(self, *, timeout_seconds):
                with DeploymentWriterLock.acquire(self, timeout_seconds=timeout_seconds) as acquired:
                    started = time.perf_counter()
                    try:
                        yield acquired
                    finally:
                        w.hold.append(time.perf_counter() - started)

        # Broker-held stops: the fill-driven exit surface, as tests/test_live_same_day_exit_shared_symbol_1210.py.
        w.batch = build_test_account(deployment_id=dep.deployment_id, expected_account=identity, broker=w.adapter,
                                     evaluate=runtime, persistence=w.store, utcnow=lambda: w.clock,
                                     writer_lock=TimedLock(identity.writer_binding), allow_fill_driven_exits=True,
                                     exit_capabilities=ExitCoverageCapabilities(stop=True, target=True),
                                     fill_handler=StubFillHandler(
                                         resolve_all=lambda: ParentResolution(complete=True, safe=True)))
        account_ref["account"] = w.batch
        w.calls = Counter()
        depth = [0]

        def counted(name, method):
            def call(*args, **kwargs):  # broker calls from outside the stub; its own inner calls are not counted
                if not depth[0]:
                    w.calls[name] += 1
                depth[0] += 1
                try:
                    return method(*args, **kwargs)
                finally:
                    depth[0] -= 1
            return call

        for name in dir(w.stub):
            method = getattr(w.stub, name)
            if name.startswith("_") or not callable(method) or name in ("set_price", "trigger_fill"):
                continue
            patch.setattr(w.stub, name, counted(name, method))
        w.parse = [0.0]
        latest_session = CycleLog.latest_session

        def timed_latest_session(log):
            started = time.perf_counter()
            try:
                return latest_session(log)
            finally:
                w.parse[0] += time.perf_counter() - started

        patch.setattr(CycleLog, "latest_session", timed_latest_session)
        w.BatchEvent = BatchEvent
        yield w
        w.store.close()
    finally:
        patch.undo()


def fill(w, tape: Tape, bar: pd.Timestamp) -> None:
    """The bar fills what rests: a market order at its open, a stop it trades through (the e2e test's _fill_bar)."""
    for order in w.stub.list_open_orders():
        o, h, low, _ = tape.bar(tape.row[order.symbol], bar)
        kind, side = order.order_type.value, order.side.value
        if kind == "market":
            price = o
        elif kind == "stop" and side == "sell" and low <= order.stop_price:
            price = min(o, order.stop_price)
        elif kind == "stop" and side == "buy" and h >= order.stop_price:
            price = max(o, order.stop_price)
        else:
            continue
        w.clock = (bar + pd.Timedelta(seconds=10)).to_pydatetime()
        w.stub.set_price(order.symbol, float(price))
        w.stub.trigger_fill(order.broker_order_id)


def live(tape: Tape, hours: pd.DataFrame, core: str, events: int) -> int:
    handler = StepTimes()
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "photontest"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="perf_live_intraday_") as folder, \
            live_world(tape, hours, core, Path(folder)) as w:
        print(f"cold read {w.cold_rows} rows: {w.cold_read:.2f} s ({tape.pages} pages, fake provider "
              f"{tape.seconds:.2f} s); warm-up {w.warm:.2f} s; peak RSS {rss_mb():.0f} MB")
        rows = []
        opened = hours.market_open.iloc[-1]
        for i in range(events):
            bar = opened + i * MINUTE
            fill(w, tape, bar)
            for k, symbol in enumerate(tape.symbols):
                w.stub.set_price(symbol, float(tape.bar(k, bar)[3]))
            close = (bar + MINUTE).to_pydatetime()
            w.clock = close + pd.Timedelta(seconds=5)
            handler.times.clear()
            w.calls.clear()
            w.stub.calls.clear()
            w.hold.clear()
            w.parse[0] = tape.seconds = 0.0
            started = time.perf_counter()
            result = w.batch.execute(w.BatchEvent(f"bench-{i}", due_key=w.clock.isoformat(),
                                                  session_id=bar.date().isoformat(), execution_boundary="open",
                                                  asof_ts=close, admission_deadline=close + MINUTE))
            total = time.perf_counter() - started
            calls = sum(w.calls.values())
            kinds = Counter(call[0] for call in w.stub.calls)
            # The sleeve has no target, so every protective order is a stop.
            stops = sum(1 for call in w.stub.calls
                        if call[0] == "protect" or (call[0] == "submit" and call[-1] == "stop"))
            held = sum(1 for p in w.stub.list_positions() if abs(p.quantity) > 0)
            row = dict(total=total, fetch=handler.times.get("engine_market_data", 0.0), fake=tape.seconds,
                       step=handler.times.get("engine_step", 0.0), reconcile=handler.times.get("engine_reconcile", 0.0),
                       checkpoint=handler.times.get("cycle_checkpoint_save", 0.0), parse=w.parse[0],
                       hold=sum(w.hold), calls=calls, cancels=kinds["cancel"], stops=stops, held=held, rss=rss_mb())
            rows.append(row)
            print(f"event {i} {result.outcome.value} {','.join(result.reasons)[:120]}: total {total:.2f} s | fetch {row['fetch']:.2f} "
                  f"(fake {row['fake']:.2f}) | step {row['step']:.2f} | reconcile {row['reconcile']:.2f} | "
                  f"checkpoint {row['checkpoint']:.2f} | latest_session {row['parse']:.3f} | "
                  f"writer hold {row['hold']:.2f} | broker calls {row['calls']} "
                  f"(stops placed {stops}, cancels {kinds['cancel']}, held {held}) | peak RSS {row['rss']:.0f} MB")
        keys = ("total", "fetch", "fake", "step", "reconcile", "checkpoint", "parse", "hold", "calls", "stops")
        print("median " + ", ".join(f"{key} {statistics.median(r[key] for r in rows):.3f}" for key in keys)
              + f"; peak RSS {rss_mb():.0f} MB")
    root.removeHandler(handler)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=900)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--events", type=int, default=10)
    ap.add_argument("--core", choices=("python", "rust"), default="python")
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args(argv)
    hours = sessions(a.sessions)
    tape = Tape(a.symbols, hours)
    print(f"{a.symbols} symbols x {a.sessions} sessions of 1m bars = {tape.rows()} rows; "
          f"core {'rust' if a.backtest else a.core}; peak RSS {rss_mb():.0f} MB after the tape")
    if a.backtest:
        return backtest(tape)
    return live(tape, hours, a.core, a.events)


if __name__ == "__main__":
    raise SystemExit(main())
