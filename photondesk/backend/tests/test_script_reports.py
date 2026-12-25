"""The robustness and signal reports of a saved run, and the days set aside, over PhotonDesk's own routes."""
import asyncio
import io
import json
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest
from tests.test_script_sweeps import desk  # noqa: F401  (the fixture: a real store, run manager and client)

import photondesk.main as main

SCRIPT = """Settings:
    StartDate: Earliest
    EndDate: Latest
Data:
    Slow: MA(C, 20)
    Mom: ROC(C, 10)
Strategy: Trend
    Side: Long
    Quantity: 20
    QtyType: Percent
    EntrySetup: C > Slow
    SetupScore: Mom
    ExitRule: C < Slow
    Slippage: 0.0005 * FillPrice
"""


@pytest.fixture
async def book(desk, monkeypatch):  # noqa: F811
    client, sid, path = desk
    rng, dates = np.random.default_rng(3), pd.bdate_range("2022-01-03", periods=300)
    lines = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for symbol in ("AAA", "BBB", "CCC", "SPY"):
        close = 50 * np.cumprod(1 + rng.normal(0.0005, 0.012, 300))
        for date, o, c in zip(dates, np.r_[close[0], close[:-1]], close):
            lines.append(f"{date.date()},{symbol},{o:.4f},{max(o, c) * 1.002:.4f},{min(o, c) * 0.998:.4f},{c:.4f},1000000")
    bars = path.with_name("prices.csv")
    bars.write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("PHOTONTEST_DEFAULT_DATA", str(bars))
    path.write_text(SCRIPT)
    await client.put(f"/api/sessions/{sid}/source", json={"source_text": SCRIPT, "source_format": "rts"})
    return client, f"/api/sessions/{sid}", path, bars


async def wait(client, url, busy=("pending", "queued", "running")):
    for _ in range(3000):
        answer = (await client.get(url)).json()
        if answer["status"] not in busy:
            return answer
        await asyncio.sleep(0.02)
    pytest.fail(f"{url} did not finish")


async def run_test(client, base, **body):
    started = await client.post(base + "/run", json={"kind": "rts_test", "engine_options": {"core": "rust_only"}, **body})
    assert started.status_code == 201, started.text
    run = await wait(client, f"{base}/runs/{started.json()['id']}")
    return run


async def test_a_report_is_about_the_run_not_about_the_text_being_edited(book):
    import photontest as pt

    client, base, path, bars = book
    run = await run_test(client, base)
    url = f"{base}/runs/{run['id']}/reports/"
    assert (await client.get(url + "robust")).status_code == 404
    # Somebody goes on editing: another rule in the editor and in the file.
    edited = SCRIPT.replace("MA(C, 20)", "MA(C, 90)")
    path.write_text(edited)
    await client.put(base + "/source", json={"source_text": edited, "source_format": "rts"})
    request = {"copies": 3, "workers": 1}
    job = (await client.post(url + "robust", json=request)).json()
    assert job["status"] in {"pending", "running"} and job["request"] == request and job["run_id"] == run["id"]
    assert (await client.post(url + "robust", json=request)).json()["id"] == job["id"]
    assert (await client.post(url + "robust", json={"copies": 4})).status_code == 409
    done = await wait(client, url + "robust")
    assert done["status"] == "completed", done["error"]
    assert "edited after this run" in done["differs"][0]
    same = pt.robust(path, source_text=SCRIPT, data=str(bars), engine_options={"core": "rust_only"}, copies=3, workers=1)
    assert done["report"]["answers"] == json.loads(json.dumps(same["answers"]))
    assert done["report"]["book"]["net_profit"] == pytest.approx(run["metrics"]["NetProfit"])
    # The same request shows the answer there is; again makes a new one.
    assert (await client.post(url + "robust", json=request)).json()["id"] == job["id"]
    again = (await client.post(url + "robust", json={**request, "again": True})).json()
    assert again["id"] != job["id"]
    await wait(client, url + "robust")
    found = (await client.post(url + "signal", json={"bars": [1, 5]})).json()
    assert found["status"] in {"pending", "running"}
    found = await wait(client, url + "signal")
    same = pt.signal(path, source_text=SCRIPT, data=str(bars), engine_options={"core": "rust_only"}, bars=[1, 5])
    assert found["report"]["answers"] == json.loads(json.dumps(same["answers"])) and found["report"]["item"] == "Trend.SetupScore"
    # Reports are no sweeps, and take no options of the other one.
    assert (await client.get(base + "/sweeps")).json() == []
    assert (await client.get(f"{base}/sweeps/{found['id']}")).status_code == 404
    assert (await client.post(url + "signal", json={"copies": 3})).status_code == 400
    assert (await client.post(url + "other", json={})).status_code == 422


async def test_a_report_waits_for_its_run_can_be_cancelled_and_says_what_failed(book, monkeypatch):
    client, base, path, bars = book
    started = (await client.post(base + "/run", json={"kind": "rts_test", "engine_options": {"core": "rust_only"}})).json()
    url = f"{base}/runs/{started['id']}/reports/robust"
    assert (await client.post(url, json={"copies": 200, "workers": 1})).status_code == 201
    for _ in range(3000):
        job = (await client.get(url)).json()
        if any(a["id"] == "costs" for a in (job["report"] or {}).get("answers", [])) or job["status"] not in {"pending", "running"}:
            break
        await asyncio.sleep(0.01)
    assert job["status"] == "running" and "more runs take about" in job["message"], job
    assert (await client.delete(url)).json()["status"] == "cancelled"
    await main._task_supervisor.shutdown()
    main._task_supervisor.start()
    kept = (await client.get(url)).json()
    assert kept["status"] == "cancelled" and {"costs", "best_trades"} <= {a["id"] for a in kept["report"]["answers"]}
    assert (await client.delete(url)).status_code == 409
    bars.write_text(bars.read_text() + "2023-03-01,AAA,50,51,49,50,1000000\n")
    await client.post(url, json={"copies": 2})
    failed = await wait(client, url)
    assert failed["status"] == "failed" and "The price file changed after this run" in failed["error"]
    # A job of an earlier process is over, whatever its row says.
    from photondesk.services import script_reports
    main._sweep_store.update_status(failed["id"], "running")
    assert (await client.get(url)).json()["status"] == "interrupted"
    assert failed["id"] not in script_reports._jobs


async def test_days_set_aside_from_the_app(book):
    client, base, path, bars = book
    full = await run_test(client, base)
    assert "tries of this script: 1." in full["rts"]["tries"]["text"] and "holdout" not in full["rts"]
    assert (await client.get(base + "/holdout")).json() == {"start": None, "viewed": None, "opened": [], "note": None}
    assert (await client.put(base + "/holdout", json={})).status_code == 400
    found = (await client.put(base + "/holdout", json={"start": "2022-12-01"})).json()
    assert found["start"] == "2022-12-01" and found["viewed"] == full["rts"]["data_used"]["last_bar"][:10]
    moved = await client.put(base + "/holdout", json={"start": "2022-06-01"})
    assert moved.status_code == 409 or moved.json()["start"] == "2022-06-01"
    listed = {run["id"]: run["shows_days_set_aside"] for run in (await client.get(base + "/runs")).json()}
    assert listed == {full["id"]: True}
    cut = await run_test(client, base)
    assert cut["id"] != full["id"] and cut["rts"]["data_used"]["last_bar"].startswith("2022-11-30")
    assert "stops on 2022-11-30" in cut["rts"]["notes"][0] and cut["rts"]["holdout"]["start"] == "2022-12-01"
    assert cut["shows_days_set_aside"] is False
    # The report of the full run leaves the days out, and says that it differs from the run on the screen.
    url = f"{base}/runs/{full['id']}/reports/signal"
    await client.post(url, json={"bars": [5]})
    report = await wait(client, url)
    assert report["status"] == "completed" and "this report stops on 2022-11-30" in report["differs"][0]
    opened = await run_test(client, base, open_holdout="final look")
    assert opened["status"] == "completed" and opened["rts"]["holdout"]["opened"] is True and opened["shows_days_set_aside"] is True
    assert opened["equity_series"]["dates"][0].startswith("2022-12-01")
    assert "final look" in (await client.get(base + "/holdout")).json()["opened"][0]
    second = await run_test(client, base, open_holdout="again")
    assert second["status"] == "failed" and "already opened" in second["error_message"]
    assert (await run_test(client, base, open_holdout="again", reopen=True))["status"] == "completed"
    assert (await client.post(base + "/run", json={"kind": "rts_optimize", "open_holdout": "x"})).status_code == 400


async def test_why_on_a_run_that_read_the_default_data(book):
    """It runs the script again to read the refusals; the same file named another way is no price change."""
    client, base, path, bars = book
    run = await run_test(client, base)
    answer = await client.post(f"{base}/runs/{run['id']}/explain", json={"strategy": "Trend", "symbol": "AAA", "date": "2022-01-04"})
    assert answer.status_code == 200 and answer.json()["decision"] == "not_recorded", answer.text


async def test_command_line_python_route_and_agent_tool_give_the_same_numbers(book, monkeypatch, capsys):
    import photontest as pt
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest.cli import main as command
    from photontest_mcp.desk_bridge import DeskBridge
    from photontest_mcp.server import PhotonTestMCPServer

    client, base, path, bars = book
    loop = asyncio.get_running_loop()
    bridge = DeskBridge({"url": "http://127.0.0.1:3200", "capability": "test-cap", "origin": "http://testserver"})

    def request(self, method, route, payload=None):
        response = asyncio.run_coroutine_threadsafe(client.request(method, route, json=payload, headers=self.headers), loop).result(timeout=30)
        if response.status_code >= 400:
            raise HTTPError(route, response.status_code, "refused", None, io.BytesIO(response.content))
        return response.json()

    monkeypatch.setattr(DeskBridge, "request", request)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(path.parent)])

    async def tool(name, **args):
        response = await asyncio.to_thread(server.handle_tool_call, name, args)
        assert response["success"], response
        return response["result"]

    core = {"core": "rust_only"}
    plain = lambda report: json.loads(json.dumps(report["answers"], default=str))
    for kind, name, given, argv in (
            ("robust", "robustness_report", {"copies": 3, "workers": 1}, ["--copies", "3", "--workers", "1"]),
            ("signal", "signal_report", {"bars": [1, 5]}, ["--bars", "1,5"])):
        python = plain(getattr(pt, kind)(path, engine_options=core, **given))
        capsys.readouterr()
        assert await asyncio.to_thread(command, [kind, str(path), "--core", "rust_only", *argv, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["answers"] == python
        monkeypatch.setattr(DeskBridge, "discover", lambda: None)
        alone = await tool(name, path=str(path), engine_options=core, **given)
        assert alone["desk_running"] is False and plain(alone["report"]) == python
        monkeypatch.setattr(DeskBridge, "discover", lambda: bridge)
        started = await tool(name, path=str(path), engine_options=core, wait=False, **given)
        assert started["status"] in {"pending", "running"} and started["run_id"]
        asked = await tool(name, run_id=started["run_id"])
        assert asked["status"] == "completed" and asked["run_id"] == started["run_id"] and plain(asked["report"]) == python
        route = await client.get(f"/api/sessions/{asked['session_id']}/runs/{asked['run_id']}/reports/{kind}")
        assert plain(route.json()["report"]) == python
    refused = await asyncio.to_thread(server.handle_tool_call, "signal_report", {"run_id": asked["run_id"], "bars": [0]})
    assert refused["success"] is False and "whole numbers" in refused["error"]
    refused = await asyncio.to_thread(server.handle_tool_call, "signal_report", {"run_id": "nope"})
    assert refused["success"] is False and "Run not found" in json.dumps(refused)


async def test_the_agent_tools_stay_inside_the_allowed_folders(book, tmp_path_factory, monkeypatch):
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest_mcp.desk_bridge import DeskBridge
    from photontest_mcp.server import PhotonTestMCPServer

    path, outside = book[2], tmp_path_factory.mktemp("outside")
    (outside / "x.rts").write_text(SCRIPT)
    (outside / "x.csv").write_text("Date\n")
    monkeypatch.setattr(DeskBridge, "discover", lambda: None)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(path.parent)])
    for args in ({"path": str(outside / "x.rts")}, {"path": str(path), "data": str(outside / "x.csv")},
                 {"path": str(path), "bindings": {"a.csv": str(outside / "x.csv")}}, {"path": str(path), "run_id": "abc"},
                 {"path": str(path), "file_bindings": {}}, {}):
        for name in ("robustness_report", "signal_report"):
            assert server.handle_tool_call(name, args)["success"] is False, args


async def test_a_report_that_cannot_even_start_is_over_and_says_so(book, monkeypatch):
    import sys

    client, base, path, bars = book
    run = await run_test(client, base)
    monkeypatch.setitem(sys.modules, "photontest.research.robust", None)  # its import fails
    url = f"{base}/runs/{run['id']}/reports/robust"
    await client.post(url, json={})
    failed = await wait(client, url)
    assert failed["status"] == "failed" and failed["error"]


async def test_a_run_is_frozen_and_shown_on_new_days(book, monkeypatch, tmp_path):
    client, base, path, bars = book
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    whole = bars.read_text().splitlines(keepends=True)
    bars.write_text("".join(line for line in whole if line[:10] < "2023-02-22" or line.startswith("Date")))  # three days are still to come
    run = await run_test(client, base)
    assert (await client.get(base + "/follow")).json() is None
    started = await client.post(f"{base}/runs/{run['id']}/follow")
    assert started.status_code == 201, started.text
    frozen = started.json()
    assert frozen["unseen"].startswith("every day from") and not frozen["changed"]

    edited = SCRIPT.replace("Quantity: 20", "Quantity: 10")
    path.write_text(edited)
    await client.put(base + "/source", json={"source_text": edited, "source_format": "rts"})
    assert (await client.get(base + "/follow")).json()["changed"]
    bars.write_text("".join(whole))
    shown = await run_test(client, base, follow=frozen["name"])
    first = shown["rts"]["follow"]["unseen"]
    assert sum(day[:10] >= first for day in shown["equity_series"]["dates"]) == 3
    assert "3 new days" in shown["rts"]["follow"]["lines"][0] and "So far 3 unseen days" in shown["rts"]["follow"]["lines"][0]
    source = main._run_store.get_source(shown["id"])["source_text"]
    assert "Quantity: 20" in source and (await client.get(base + "/follow")).json()["unseen"].startswith("3 unseen days")
    assert (await client.post(base + "/run", json={"kind": "rts_test", "follow": "other"})).status_code == 404
