"""A result near or above the size limit is kept: by day, then without its largest parts, never thrown away."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photondesk.db import get_connection, init_db
from photondesk.models import SessionCreate
from photondesk.services.run_manager import RunManager, _json_bytes
from photondesk.services.run_stats import compute_window_metrics
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.strategy_stats import strategy_window

SCRIPT = """Settings:
    DataFile: bars.csv
    BarSize: Hourly
    AccountSize: 100000
""" + "".join(f"""
Strategy: {name}
    Side: Long
    EntrySetup: Symbol = ${symbol} and C > MA(C, 9)
    ExitRule: C < MA(C, 9)
    EntryTime: NextOpen
    ExitTime: NextOpen
    MaxPositions: 1
    QtyType: Percent
    Quantity: 45
    Commission: 1
""" for name, symbol in (("A", "AAA"), ("B", "BBB")))


@pytest.fixture(scope="module")
def hourly(tmp_path_factory):
    """(result model, rts envelope) of an hourly script run, as the worker hands them over."""
    from photontest.app_services.domain.models import ResultModel
    from photontest.app_services.worker.worker_main import run_rts_workload

    folder = tmp_path_factory.mktemp("hourly")
    times, rng = pd.date_range("2024-01-01", periods=24 * 60, freq="h"), np.random.default_rng(2)
    frames = []
    for symbol in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(times))))
        frames.append(pd.DataFrame({"Date": times.strftime("%Y-%m-%d"), "Time": times.strftime("%H:%M"), "Symbol": symbol, "Open": close,
                                    "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1e6}).round(4))
    pd.concat(frames).sort_values(["Date", "Time", "Symbol"]).to_csv(folder / "bars.csv", index=False)
    (folder / "book.rts").write_text(SCRIPT)
    (folder / "spec.json").write_text(json.dumps({"kind": "rts_test", "origin_path": str(folder / "book.rts"), "source_text": SCRIPT,
                                                  "engine_options": {"core": "rust_only"}}))
    (folder / "out").mkdir()
    run_rts_workload(str(folder / "spec.json"), str(folder / "out"))
    return (ResultModel.from_json((folder / "out" / "result.json").read_text()),
            {**json.loads((folder / "out" / "rts.json").read_text()), "files": []})


@pytest.fixture
def save(hourly, tmp_path):
    init_db(tmp_path / "desk.db")
    conn = get_connection(tmp_path / "desk.db")
    store = RunStore(conn)
    session = SessionStore(conn).create(SessionCreate(name="s"))

    def saved(limit):
        model, envelope = hourly
        run = store.create_run(session.id, None, None, kind="rts_test")
        manager = RunManager(store, max_result_bytes=limit, database_path=tmp_path / "desk.db")
        manager._persist_result_model(run.id, None, None, model, [], time.monotonic(), [], rts=dict(envelope))
        manager.close()
        size = _json_bytes(store.result_payload(run.id))
        return store.get(run.id), store.get_strategy_data(run.id), size
    yield saved
    conn.close()


def _same(ours, theirs, but):
    differ = {key for key, value in ours.items() if value != theirs[key] and not (
        isinstance(value, float) and isinstance(theirs[key], float) and value == pytest.approx(theirs[key], rel=1e-6, abs=1e-9))}
    assert differ <= set(but), {key: (ours[key], theirs[key]) for key in differ}


def test_what_the_rest_says_is_saved_once(save, hourly):
    run, data, size = save(10**9)
    assert "drawdowns" not in run.equity_series and "note" not in run.equity_series
    assert data["exposure"] == run.equity_series["exposure"] == hourly[0].exposure
    assert len(run.equity_series["dates"]) == 24 * 60


def test_a_large_hourly_run_is_saved_by_day_with_the_same_numbers(save):
    whole, whole_data, size = save(10**9)
    run, data, small = save(int(size * 1.5))
    series = run.equity_series
    assert len(series["dates"]) == 60 and small < size / 2 and "daily values" in series["note"]
    assert run.metrics == whole.metrics and len(run.trades) == len(whole.trades)
    assert [trade["entry_date"] for trade in run.trades] == [trade["entry_date"] for trade in whole.trades]
    for trade in run.trades:
        assert series["dates"][trade["exit_date_idx"]] == trade["exit_date"][:10]
    for window in ((None, None), ("2024-01-15", "2024-02-10")):
        ours, theirs = (compute_window_metrics(found, *window)["metrics"] for found in (whole, run))
        _same(ours, theirs, but={"MaxExposure"})
        assert theirs["MaxExposure"] is None  # the highest hour is not in daily values
    ours, theirs = (strategy_window(found, kept, "2024-01-15", "2024-02-10")["strategies"]
                    for found, kept in ((whole, whole_data), (run, data)))
    for one, other in zip(ours, theirs, strict=True):
        _same(one["metrics"], other["metrics"], but={"MaxExposure"})


def test_a_run_too_large_even_then_keeps_its_numbers_and_trades(save):
    whole, _, size = save(10**9)
    trades = _json_bytes(whole.trades)
    run, data, small = save(trades + 25_000)
    assert run.status == "completed" and run.metrics == whole.metrics and len(run.trades) == len(whole.trades)
    assert list(run.equity_series["curves"]) == ["Combined"]
    assert set(run.equity_series["exposure"]) == {"Combined", "Combined_net"}
    assert "Left out: the strategies' curves" in run.equity_series["note"] and "the trades" not in run.equity_series["note"]
    assert compute_window_metrics(run, "2024-01-15", "2024-02-10")["metrics"]["Sharpe"] is not None
    run, _, _ = save(40_000)
    assert run.status == "completed" and run.metrics == whole.metrics and run.trades == []
    assert "the trades" in run.equity_series["note"] and "daily values" in run.equity_series["note"]


def test_the_note_itself_never_makes_a_run_too_large(save, monkeypatch):
    """What was left just fitted, the sentence about it came on top, and the run was refused for 37 bytes."""
    checked, check = [], RunManager._check_result_budget
    monkeypatch.setattr(RunManager, "_check_result_budget", lambda self, payload: (checked.append(_json_bytes(payload)), check(self, payload)))
    whole, _, _ = save(10**9)
    run, _, _ = save(_json_bytes(whole.trades) + 26_500)
    assert "Left out" in run.equity_series["note"]
    for limit in range(checked[-1] - 300, checked[-1], 60):  # what is left fits, with the note it does not
        assert save(limit)[0].status == "completed" and checked[-1] <= limit


def test_a_run_saved_earlier_with_both_copies_opens(save, tmp_path):
    run, data, _ = save(10**9)
    conn = get_connection(tmp_path / "desk.db")
    payload = json.loads(conn.execute("SELECT result_data FROM runs WHERE id = ?", (run.id,)).fetchone()[0])
    payload["exposure"] = payload["equity_series"].pop("exposure")
    payload["equity_series"]["drawdowns"] = {"Combined": [0.0] * len(run.equity_series["dates"])}
    conn.execute("UPDATE runs SET result_data = ? WHERE id = ?", (json.dumps(payload), run.id))
    store = RunStore(conn)
    assert store.get_strategy_data(run.id)["exposure"] == data["exposure"]
    assert "drawdowns" not in store.get(run.id).equity_series
    conn.close()


async def test_the_page_gets_no_values_per_bar_it_does_not_read(save, monkeypatch):
    from photondesk.routes import runs as route

    run, _, _ = save(10**9)
    monkeypatch.setattr(route, "_get_run_store", lambda: SimpleNamespace(get=lambda _: run))
    monkeypatch.setattr(route, "_runs_with_days_set_aside", lambda _: set())
    series = route.get_run(run.session_id, run.id).equity_series
    assert set(series["strategy_percent"]) == {"Strategy: A [alloc]", "Strategy: B [alloc]"}
    assert series["strategy_percent"]["Strategy: A [alloc]"]["percent_base"] == "account"
    assert "realtest_period_profit" not in series["realtest_accounting"] and series["realtest_accounting"]["realtest_first_entry_date"]
