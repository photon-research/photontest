"""The Share button's routes: preview what goes out, upload only that, list and delete (against a local fake)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore

SCRIPT = "Settings:\n    BarSize: Daily\n    AccountSize: 100000\n\nStrategy: A\n    Side: Long\n"


class _Fake(BaseHTTPRequestHandler):
    shares: dict = {}
    cards: dict = {}

    def log_message(self, *args):
        pass

    def _send(self, status, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        share_id = f"desk{len(self.shares):06d}"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.cards[share_id] = body.pop("card", None)
        self.shares[share_id] = body
        self._send(201, {"id": share_id, "url": f"http://x/r/{share_id}", "token": f"t-{share_id}"})

    def do_DELETE(self):
        share_id = self.path.rsplit("/", 1)[-1]
        ok = self.headers.get("Authorization") == f"Bearer t-{share_id}" and self.shares.pop(share_id, None)
        self._send(204 if ok else 403, None if ok else {"error": "wrong token"})


@pytest.fixture()
def service(tmp_path, monkeypatch):
    _Fake.shares, _Fake.cards = {}, {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PHOTONTEST_SHARE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("PHOTONTEST_SHARE_STORE", str(tmp_path / "shares.json"))
    yield _Fake.shares
    server.shutdown()


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    main_module._session_store = SessionStore(conn)
    main_module._run_store = RunStore(conn)
    yield main_module._session_store, main_module._run_store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _finished_run(session_store, run_store, *, source_format="rts", data_source="/data/etfs.csv"):
    cfg = {"name": "Desk Book", "strategies": []}
    session = session_store.create(SessionCreate(name="Desk Book", portfolio_config=cfg))
    run = run_store.create_run(session.id, cfg, data_source,
                               source={"source_text": SCRIPT, "source_format": source_format,
                                       "source_kind": "session"})
    dates = [f"2020-01-{day:02d}" for day in range(1, 31)]
    curve = [100_000 * (1 + 0.002 * i) for i in range(30)]
    run_store.complete_run(
        run.id, {"CAGR": 0.12, "MaxDD": 4.0, "Sharpe": 1.1, "Trades": 1},
        {"dates": dates, "curves": {"Combined": curve, "Benchmark: SPY": [c * 0.99 for c in curve]}},
        [{"entry_date": 2, "exit_date": 9, "symbol": "SPY", "side": "long", "entry_price": 300.0,
          "exit_price": 306.0, "pnl": 60.0}],
        5)
    return session, run


@pytest.mark.asyncio
async def test_preview_then_upload_exactly_that_then_delete(client, stores, service):
    session, run = _finished_run(*stores)
    base = f"/api/sessions/{session.id}/runs/{run.id}/share"
    shown = (await client.post(f"{base}/preview", json={"with_script": True})).json()
    assert "Sent:" in shown["preview"] and service == {}
    assert shown["payload"]["benchmark"]["name"] == "SPY"
    assert shown["payload"]["script"]["text"] == SCRIPT
    assert "AccountSize" not in json.dumps(shown["payload"]["settings"])

    stale = await client.post(base, json={"with_script": False, "digest": shown["digest"]})
    assert stale.status_code == 409 and service == {}  # not what the person saw

    assert shown["card"].startswith("data:image/png;base64,")
    made = (await client.post(base, json={"with_script": True, "digest": shown["digest"]})).json()
    assert service[made["id"]] == shown["payload"]
    assert _Fake.cards[made["id"]] == shown["card"].split(",", 1)[1]  # the picture the dialog showed
    assert made["markdown"] == f"[![PhotonTest backtest]({made['url']}/badge.svg)]({made['url']})"
    assert [entry["id"] for entry in (await client.get("/api/shares")).json()] == [made["id"]]
    assert "token" not in (await client.get("/api/shares")).text

    assert (await client.delete(f"/api/shares/{made['id']}")).status_code == 204
    assert service == {} and (await client.get("/api/shares")).json() == []


@pytest.mark.asyncio
async def test_only_an_rts_script_can_go_out(client, stores, service):
    session, run = _finished_run(*stores, source_format="pts")
    answer = await client.post(f"/api/sessions/{session.id}/runs/{run.id}/share/preview", json={"with_script": True})
    assert answer.status_code == 400
    plain = await client.post(f"/api/sessions/{session.id}/runs/{run.id}/share/preview", json={})
    assert plain.status_code == 200 and plain.json()["payload"]["script"] is None


@pytest.mark.asyncio
async def test_made_up_demo_prices_are_not_shared(client, stores, service):
    session, run = _finished_run(*stores, data_source="demo_etf")
    answer = await client.post(f"/api/sessions/{session.id}/runs/{run.id}/share/preview", json={})
    assert answer.status_code == 400 and "made-up" in answer.text
