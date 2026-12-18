"""An RTS Test keeps what the run header shows: the data read, the funding total, metric states."""

import asyncio
import time

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_manager import RunManager
from photondesk.services.run_receipt import _package_version
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore

SCRIPT = """Import:
    DataSource: CSV
    CSVFile: funded.csv
    CSVFields: Date,Time,Symbol,Open,High,Low,Close,Volume,funding_rate
    BarSize: Hourly
    SaveAs: funded.rtd
Settings:
    DataFile: funded.rtd
    AccountSize: 10000
    BarSize: Hourly
    Funding: FundingFee
Strategy: Hold
    Side: Long
    Quantity: 10
    QtyType: Shares
    MaxPositions: 1
    EntrySetup: BarNum = 1
    ExitRule: 0
"""


@pytest.fixture()
def stores(tmp_path):
    init_db(tmp_path / "test.db")
    conn = get_connection(tmp_path / "test.db")
    session_store, run_store = SessionStore(conn), RunStore(conn)
    main_module._session_store, main_module._run_store = session_store, run_store
    main_module._run_manager = RunManager(run_store)
    yield session_store
    conn.close()
    main_module._session_store = main_module._run_store = main_module._run_manager = None


def _write_bars(path):
    rows = []
    for i in range(48):
        day, hour = 4 + i // 24, i % 24
        rate = 0.0001 if hour % 8 == 0 else 0.0
        price = 100 + i  # rising: the one trade wins, so there is no losing trade
        rows.append(f"2025-01-{day:02d},{hour:02d}:00,AAA,{price},{price + 1},{price - 1},{price},10,{rate}")
    path.write_text("Date,Time,Symbol,Open,High,Low,Close,Volume,funding_rate\n" + "\n".join(rows) + "\n")


@pytest.mark.asyncio
async def test_rts_test_keeps_data_used_funding_and_metric_states(stores, tmp_path):
    _write_bars(tmp_path / "funded.csv")
    script = tmp_path / "hold.rts"
    script.write_text(SCRIPT)
    session = stores.create(SessionCreate(
        name="hold", source_text=SCRIPT, source_format="rts", source_origin="source", origin_path=str(script),
    ))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(f"/api/sessions/{session.id}/run", json={"kind": "rts_test"})
        assert resp.status_code == 201, resp.text
        deadline = time.monotonic() + 600
        while True:
            run = (await client.get(f"/api/sessions/{session.id}/runs/{resp.json()['id']}")).json()
            if run["status"] not in ("pending", "queued", "running") or time.monotonic() > deadline:
                break
            await asyncio.sleep(0.2)
    assert run["status"] == "completed", run["error_message"]
    used = run["rts"]["data_used"]
    assert (used["origin"], used["rows"], used["symbols"]) == ("script", 48, 1)
    assert used["source"].endswith("funded.csv")
    assert (used["first_bar"], used["last_bar"]) == ("2025-01-04 00:00:00", "2025-01-05 23:00:00")
    # A long pays funding: the total is the trades' own funding.
    assert run["rts"]["funding"] < 0
    assert run["rts"]["funding"] == pytest.approx(sum(t["funding_accrual"] for t in run["trades"]))
    # One winning trade and no loser: the engine's PF is +inf, kept as a state.
    assert [t["pnl"] > 0 for t in run["trades"]] == [True]
    assert run["rts"]["metric_states"]["ProfitFactor"]["status"] == "positive_infinity"
    assert run["metrics"].get("ProfitFactor") is None
    # A script run has no receipt: the version that made it is kept here, as a receipt would.
    assert run["receipt"] is None
    assert run["rts"]["photontest_version"] == _package_version()
