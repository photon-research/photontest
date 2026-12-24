"""The trade chart and "Why?" of a script run: from the bars and refusals that run used, or a plain reason why not."""

import json
import os

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore

SCRIPT = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd
Settings:
    DataFile: bars.rtd
    StartDate: 2024-01-02
    EndDate: Latest
    AccountSize: 100000
    SaveTradesAs: mine.csv
Strategy: Best
    Side: Long
    Quantity: 10
    QtyType: Shares
    MaxPositions: 1
    EntrySetup: DayOfWeek = 3
    SetupScore: C
    EntryTime: NextOpen
    ExitRule: BarsHeld >= 3
"""


@pytest.fixture()
def stores(tmp_path):
    init_db(tmp_path / "test.db")
    conn = get_connection(tmp_path / "test.db")
    main_module._session_store, main_module._run_store = SessionStore(conn), RunStore(conn)
    yield main_module._session_store, main_module._run_store
    conn.close()
    main_module._session_store = main_module._run_store = None


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture()
def script_run(stores, tmp_path):
    """(url, script folder, run id) of a stored Test: on Thursdays CCC is bought and AAA and BBB are refused."""
    from photontest.app_services.worker.worker_main import run_rts_workload
    from photondesk.services.run_manager import _equity_series_from_result_model, _normalize_trades
    from photontest.app_services.domain.models import ResultModel

    days = pd.bdate_range("2024-01-01", periods=40)
    rows = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for i, day in enumerate(days):
        for k, symbol in enumerate(("AAA", "BBB", "CCC")):
            close = 100 + k * 10 + i
            rows.append(f"{day.date()},{symbol},{close - 0.5},{close + 1},{close - 1},{close},1000")
    folder = tmp_path / "scripts"
    folder.mkdir()
    (folder / "bars.csv").write_text("\n".join(rows) + "\n")
    script = folder / "best.rts"
    script.write_text(SCRIPT)
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (tmp_path / "spec.json").write_text(json.dumps({
        "kind": "rts_test", "origin_path": str(script), "source_text": SCRIPT,
        "engine_options": {"core": "rust_only"}}))
    run_rts_workload(str(tmp_path / "spec.json"), str(artifact))
    model = ResultModel.from_json((artifact / "result.json").read_text())
    sessions, runs = stores
    session = sessions.create(SessionCreate(name="best", source_text=SCRIPT, source_format="rts",
                                            source_origin="source", origin_path=str(script)))
    run = runs.create_run(session.id, None, None, kind="rts_test",
                          source={"source_text": SCRIPT, "source_format": "rts", "source_kind": "session"})
    runs.complete_run(run.id, metrics=model.portfolio_metrics, equity_series=_equity_series_from_result_model(model),
                      trades=_normalize_trades(model.trades), duration_ms=1,
                      rts=json.loads((artifact / "rts.json").read_text()))
    return f"/api/sessions/{session.id}/runs/{run.id}", folder, run.id


async def _why(client, url, symbol, date):
    return await client.post(f"{url}/explain", json={"strategy": "Best", "symbol": symbol, "date": date})


@pytest.mark.asyncio
async def test_the_chart_draws_the_bars_the_script_run_read(client, script_run):
    url, *_ = script_run
    answer = await client.get(f"{url}/bars?symbol=CCC&start=2024-01-03&end=2024-01-05")
    assert answer.status_code == 200, answer.text
    assert answer.json()["bars"][0] == {
        "time": "2024-01-03", "open": 121.5, "high": 123.0, "low": 121.0, "close": 122.0, "volume": 1000.0}
    assert [bar["time"] for bar in answer.json()["bars"]] == ["2024-01-03", "2024-01-04", "2024-01-05"]


def _touch(bars):
    later = bars.stat().st_mtime + 5
    os.utime(bars, (later, later))


@pytest.mark.asyncio
async def test_a_changed_price_file_draws_with_a_note_while_it_has_the_trade(client, script_run):
    url, folder, _ = script_run
    bars = folder / "bars.csv"
    assert (await client.get(f"{url}/bars?symbol=CCC")).json()["note"] is None
    _touch(bars)
    window = f"{url}/bars?symbol=CCC&start=2024-01-03&end=2024-01-05"
    changed = (await client.get(window)).json()
    assert len(changed["bars"]) == 3 and changed["note"] == (
        "The price file changed after this run. The chart shows the file as it is now.")
    text = bars.read_text()
    bars.write_text("\n".join(line for line in text.splitlines() if not line.startswith("2024-01-04,CCC")) + "\n")
    cut = await client.get(window)  # the entry day is no longer in the file
    assert cut.status_code == 400 and "no longer have CCC on these dates" in cut.json()["detail"]


@pytest.mark.asyncio
async def test_a_chart_from_a_data_store_says_the_prices_were_read_again(client, script_run, stores, monkeypatch):
    url, folder, run_id = script_run
    used = {"source": "flexdata:AAA,BBB,CCC", "size": None, "rows": 1, "symbols": 3, "first_bar": "", "last_bar": ""}
    runs = stores[1]
    get = type(runs).get
    monkeypatch.setattr(type(runs), "get", lambda self, key: (
        run := get(self, key), run.rts.update(data_used=used))[0])
    answer = (await client.get(f"{url}/bars?symbol=CCC&start=2024-01-03&end=2024-01-05")).json()
    assert len(answer["bars"]) == 3 and answer["note"].startswith("Read again from flexdata:AAA,BBB,CCC.")


@pytest.mark.asyncio
async def test_why_on_a_changed_price_file_answers_only_from_what_is_stored(client, script_run):
    url, folder, _ = script_run
    _touch(folder / "bars.csv")
    assert (await _why(client, url, "CCC", "2024-01-04")).json()["decision"] == "filled"
    refusal = await _why(client, url, "AAA", "2024-01-04")
    assert refusal.status_code == 400 and "changed after this run" in refusal.json()["detail"]


@pytest.mark.asyncio
async def test_no_chart_from_a_price_file_that_is_gone(client, script_run):
    url, folder, _ = script_run
    (folder / "bars.csv").unlink()
    gone = await client.get(f"{url}/bars?symbol=CCC")
    assert gone.status_code == 400 and f"price file is gone: {folder / 'bars.csv'}" in gone.json()["detail"]


@pytest.mark.asyncio
async def test_why_says_only_what_the_script_run_recorded(client, script_run):
    url, folder, _ = script_run
    before = sorted(path.name for path in folder.iterdir())
    taken = (await _why(client, url, "CCC", "2024-01-04")).json()
    assert taken["decision"] == "filled" and taken["fill"] == {
        "outcome": "filled", "filled_shares": 10.0, "exec_price": pytest.approx(122.5)}
    held = (await _why(client, url, "CCC", "2024-01-05")).json()
    assert held["decision"] == "already_held" and "2024-01-04" in held["note"]
    refused = (await _why(client, url, "AAA", "2024-01-04")).json()
    assert (refused["decision"], refused["reason"], refused["blockers"]) == (
        "rejected", "max_positions", {"strategy": "Best"})
    quiet = (await _why(client, url, "AAA", "2024-01-03")).json()
    assert quiet["decision"] == "not_recorded" and "No trade and no refusal" in quiet["note"]
    assert set(taken) == set(held) == set(refused) == set(quiet)  # one answer shape
    weekend = await _why(client, url, "AAA", "2024-01-06")
    assert weekend.status_code == 400 and "not a bar" in weekend.json()["detail"]
    assert sorted(path.name for path in folder.iterdir()) == before  # the rerun wrote no export


@pytest.mark.asyncio
async def test_why_explains_the_selected_one_of_two_trades_on_a_day(client, script_run, stores):
    url, _, run_id = script_run
    payload = stores[1].result_payload(run_id)
    first = next(i for i, trade in enumerate(payload["trades"]) if trade["symbol"] == "CCC")
    payload["trades"].insert(first + 1, {**payload["trades"][first], "quantity": 25.0, "entry_price": 99.0})
    stores[1]._conn.execute("UPDATE runs SET result_data = ? WHERE id = ?", (json.dumps(payload), run_id))
    ask = {"strategy": "Best", "symbol": "CCC", "date": "2024-01-04"}
    second = (await client.post(f"{url}/explain", json={**ask, "trade_index": first + 1})).json()
    assert (second["fill"]["filled_shares"], second["fill"]["exec_price"]) == (25.0, 99.0)
    assert (await client.post(f"{url}/explain", json=ask)).json()["fill"]["filled_shares"] == 10.0


@pytest.mark.asyncio
async def test_a_saved_refusal_log_needs_no_rerun(client, script_run, stores):
    url, folder, run_id = script_run
    payload = stores[1].result_payload(run_id)
    payload["refused_entries"] = [
        {"date": "2024-01-04 00:00:00", "strategy": "Best", "symbol": "AAA", "reason_code": 1,
         "cap_name": "max_positions", "cap_owner_type": "strategy", "cap_owner": "Best"},
        {"truncated": 7, "reason": "truncated: 7 more"}]
    stores[1]._conn.execute("UPDATE runs SET result_data = ? WHERE id = ?", (json.dumps(payload), run_id))
    (folder / "bars.csv").unlink()
    assert (await _why(client, url, "AAA", "2024-01-04")).json()["reason"] == "max_positions"
    assert "it ends on 2024-01-04" in (await _why(client, url, "AAA", "2024-01-11")).json()["note"]


def test_why_names_rules_from_an_include_and_from_a_template(tmp_path):
    from types import SimpleNamespace

    from photondesk.services.explain_service import _rules
    from photontest.rts_variants import _snapshot, _source_hash

    text = "Include: parts.rts\nStrategy: A\n    Using: Dip\n    ExitRule: C > 2\n"
    part, script = tmp_path / "parts.rts", tmp_path / "main.rts"
    part.write_text("Template: Dip\n    Side: Long\n    EntrySetup: C < 1\n    ExitRule: C > 9\n")
    run = SimpleNamespace(rts={"resolved_source_sha256": _source_hash(_snapshot(script, text)[3])})
    rules = _rules(run, "A", text, str(script))
    assert (rules["EntrySetup"], rules["ExitRule"]) == ("C < 1", "C > 2")
    part.write_text("Template: Dip\n    EntrySetup: C < 5\n")
    assert _rules(run, "A", text, str(script)) == {}  # not the rules the run had
    part.unlink()
    assert _rules(run, "A", text, str(script)) == {}
