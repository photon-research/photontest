"""First run: the default scripts folder, the starter script, RTS examples as copies, one session per file."""
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.models import SessionCreate
from photondesk.services.library_service import STARTER_DATA, STARTER_SCRIPT, LibraryService
from photondesk.services.session_store import SessionStore


@pytest.fixture()
def scripts_dir(tmp_path, monkeypatch):
    folder = tmp_path / "PhotonTest" / "scripts"
    monkeypatch.setenv("PHOTONDESK_SCRIPTS_DIR", str(folder))
    return folder


@pytest.fixture()
def client(tmp_path, scripts_dir):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    examples = tmp_path / "rts_examples"
    examples.mkdir()
    (examples / "trend.rts").write_text("Strategy: Trend\n    EntrySetup: C > O\n")
    service = LibraryService(conn, builtin_examples_path=tmp_path / "dsl", builtin_rts_path=examples)
    from photondesk.routes.library import router, set_service

    set_service(service)
    main_module._session_store = SessionStore(conn)
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app), service, examples
    set_service(None)
    main_module._session_store = None
    conn.close()


def test_default_root_is_created_on_first_use_only(client, scripts_dir):
    http, _service, _ = client
    before = http.get("/api/library/default-root").json()
    assert before == {"path": str(scripts_dir.resolve()), "root": None}
    assert not scripts_dir.exists()
    made = http.post("/api/library/default-root").json()
    assert scripts_dir.is_dir()
    assert made["root"]["path"] == str(scripts_dir.resolve()) and made["root"]["label"] == "Scripts"
    # A second call reuses the same library root.
    again = http.post("/api/library/default-root").json()
    assert again["root"]["id"] == made["root"]["id"]
    roots = http.get("/api/library/roots").json()
    assert [r["id"] for r in roots if not r["builtin"]] == [made["root"]["id"]]


def test_starter_script_runs_on_its_own_bundled_data(client, scripts_dir):
    http, _service, _ = client
    loaded = http.post("/api/library/starter").json()
    script = scripts_dir.resolve() / STARTER_SCRIPT
    assert loaded["origin_path"] == str(script) and loaded["source_format"] == "rts"
    assert f"DataFile: {STARTER_DATA}" in loaded["source_text"]
    data = scripts_dir / STARTER_DATA
    assert data.read_text().splitlines()[0] == "Date,Symbol,Open,High,Low,Close,Volume"
    # The check (the run's compiler without bars) finds the data and no problem.
    from photontest.rts_check import check_rts

    assert [d for d in check_rts(script) if d.severity == "error"] == []
    assert loaded["run_on_open"]  # the shipped example: Desk runs it once on its first start
    # An edited starter is never overwritten, and never run without the user.
    script.write_text(loaded["source_text"] + "// mine\n")
    edited = http.post("/api/library/starter").json()
    assert edited["source_text"].endswith("// mine\n") and not edited["run_on_open"]


def test_starter_opens_the_quickstart_book_when_its_prices_exist(client, scripts_dir):
    """After `photontest quickstart` saved its prices in the scripts folder, a fresh PhotonDesk opens that book."""
    from photontest import quickstart as demo

    http, _service, _ = client
    prices = scripts_dir / demo.DATA_FILE
    prices.parent.mkdir(parents=True)
    demo.data.made_up_panel().to_parquet(prices)
    loaded = http.post("/api/library/starter").json()
    script = scripts_dir.resolve() / demo.SCRIPT_NAME
    assert loaded["origin_path"] == str(script)
    assert loaded["source_text"] == demo.SCRIPT.read_text(encoding="utf-8")
    assert not (scripts_dir / STARTER_SCRIPT).exists()
    from photontest.rts_check import check_rts

    assert [d for d in check_rts(script) if d.severity == "error"] == []
    assert loaded["run_on_open"]
    # The user's edited copy is never overwritten, and never run without the user.
    script.write_text(loaded["source_text"] + "// mine\n")
    edited = http.post("/api/library/starter").json()
    assert edited["source_text"].endswith("// mine\n") and not edited["run_on_open"]


def test_rts_example_opens_as_the_users_own_copy(client, scripts_dir):
    http, _service, examples = client
    roots = http.get("/api/library/roots").json()
    assert [r["id"] for r in roots] == ["builtin-rts"]  # a missing examples folder is not listed
    tree = http.get("/api/library/browse/builtin-rts").json()
    # The two first-run scripts are listed with the examples.
    assert [c["name"] for c in tree["children"]] == [STARTER_SCRIPT, "classic_etf_portfolio.rts", "trend.rts"]
    loaded = http.get("/api/library/load", params={"root_id": "builtin-rts", "path": "trend.rts"}).json()
    copy = scripts_dir.resolve() / "examples" / "trend.rts"
    assert loaded["origin_path"] == str(copy)
    assert copy.read_text() == (examples / "trend.rts").read_text()
    # New files never go into the examples.
    resp = http.post("/api/library/scripts", json={"root_id": "builtin-rts", "path": "x.rts", "source_text": ""})
    assert resp.status_code == 422
    assert http.delete("/api/library/roots/builtin-rts").status_code == 403


def test_first_run_scripts_open_from_the_library_with_their_prices(client, scripts_dir, monkeypatch):
    from photontest import quickstart as demo

    http, _service, _ = client

    def load(name):
        return http.get("/api/library/load", params={"root_id": "builtin-rts", "path": name})

    assert load(STARTER_SCRIPT).json()["origin_path"] == str(scripts_dir.resolve() / STARTER_SCRIPT)
    assert (scripts_dir / STARTER_DATA).is_file()

    def offline(path):
        raise demo.QuickstartDataError("No connection.")

    monkeypatch.setattr(demo.data, "download", offline)
    refused = load(demo.SCRIPT_NAME)
    assert refused.status_code == 422 and "could not be downloaded" in refused.json()["detail"]
    assert not (scripts_dir / demo.SCRIPT_NAME).exists()
    monkeypatch.setattr(demo.data, "download", lambda path: demo.data.made_up_panel().to_parquet(path))
    (scripts_dir / "data").mkdir(exist_ok=True)
    assert load(demo.SCRIPT_NAME).json()["origin_path"] == str(scripts_dir.resolve() / demo.SCRIPT_NAME)
    assert (scripts_dir / demo.DATA_FILE).is_file()


def test_the_scripts_folder_comes_first_once_it_exists(client, scripts_dir, tmp_path):
    http, _service, _ = client
    other = tmp_path / "other"
    other.mkdir()
    http.post("/api/library/roots", json={"path": str(other), "label": "Other"})
    scripts_dir.mkdir(parents=True)  # as `photontest quickstart` leaves it
    assert [r["label"] for r in http.get("/api/library/roots").json()] == ["Scripts", "Other", "RTS Examples"]


def test_session_for_a_file_is_the_one_already_opened(client, tmp_path):
    http, _service, _ = client
    path = str(tmp_path / "a.rts")
    assert http.get("/api/library/session", params={"path": path}).json() is None
    made = main_module._session_store.create(SessionCreate(
        name="a", source_format="rts", source_text="", source_origin="source", origin_path=path, workspace_id=2,
    ))
    assert http.get("/api/library/session", params={"path": path}).json() == {
        "id": made.id, "name": "a", "workspace_id": 2,
    }


def test_py_examples_have_no_downloading_benchmark(tmp_path):
    (tmp_path / "hello.py").write_text(
        'from photontest.advanced_strategy import AdvancedStrategy\n'
        'strategy = AdvancedStrategy(name="Hello", side="long", entry_setup="C>0", exit_rule="C<0")\n'
    )
    db_path = tmp_path / "t.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        loaded = LibraryService(conn, builtin_examples_path=tmp_path).load("builtin", "hello.py")
        assert loaded["portfolio_config"]["benchmark_source"] == ""
        assert "yfinance" not in loaded["source_text"]
    finally:
        conn.close()
