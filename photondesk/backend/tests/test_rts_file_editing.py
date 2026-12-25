"""Authored .rts files edited in place: lossless read, save back, outside edits, live check."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.routes.library import set_service
from photondesk.services.library_service import LibraryService
from photondesk.services.session_store import SessionStore

# A Windows-ANSI (cp1252) script with CRLF line ends, é and ° in comments.
ANSI_SCRIPT = (
    "// Stratégie: 20° trend\r\n"
    "Settings:\r\n"
    "    AccountSize: 100000\r\n"
    "\r\n"
    "Strategy: Trend\r\n"
    "    Side: Long\r\n"
    "    EntrySetup: C > MA(C, 20)   // prix élevé\r\n"
    "    ExitRule: C < MA(C, 20)\r\n"
).encode("cp1252")


@pytest.fixture()
def desk(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    store = SessionStore(conn)
    library = LibraryService(conn, builtin_examples_path=tmp_path / "builtin")
    main_module._session_store = store
    set_service(library)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    client = TestClient(app)
    root_id = client.post("/api/library/roots", json={"path": str(scripts), "label": "Scripts"}).json()["id"]
    yield client, scripts, root_id
    set_service(None)
    main_module._session_store = None
    conn.close()


def _open(client, root_id, name):
    """Open a library .rts file as a session, as the Library panel does."""
    loaded = client.get("/api/library/load", params={"root_id": root_id, "path": name}).json()
    session = client.post("/api/sessions", json={
        "name": Path(name).stem,
        "source_text": loaded["source_text"],
        "source_format": "rts",
        "source_origin": "source",
        "origin_path": loaded["origin_path"],
        "origin_file": loaded["origin_file"],
    }).json()
    return loaded, session


def test_ansi_script_opens_without_losing_characters(desk):
    client, scripts, root_id = desk
    (scripts / "ansi.rts").write_bytes(ANSI_SCRIPT)
    loaded, session = _open(client, root_id, "ansi.rts")
    assert "Stratégie: 20° trend" in loaded["source_text"]
    assert "prix élevé" in loaded["source_text"]
    assert "\r" not in loaded["source_text"]
    assert loaded["origin_file"]["encoding"] == "cp1252"
    assert loaded["origin_file"]["newline"] == "\r\n"
    assert session["origin_file"] == loaded["origin_file"]


def test_ansi_save_is_byte_exact_outside_the_edited_line(desk):
    client, scripts, root_id = desk
    path = scripts / "ansi.rts"
    path.write_bytes(ANSI_SCRIPT)
    loaded, session = _open(client, root_id, "ansi.rts")
    edited = loaded["source_text"].replace("    AccountSize: 100000", "    AccountSize: 250000")
    resp = client.post(f"/api/sessions/{session['id']}/file/save", json={"source_text": edited}).json()
    assert resp["status"] == "saved"
    assert path.read_bytes() == ANSI_SCRIPT.replace(b"AccountSize: 100000", b"AccountSize: 250000")
    assert resp["session"]["source_text"] == edited
    assert resp["session"]["origin_file"]["encoding"] == "cp1252"
    # The new stamp is the file as written: the status is clean again.
    status = client.get(f"/api/sessions/{session['id']}/file").json()
    assert status["state"] == "same"
    assert status["disk_text"] == edited


def test_character_outside_cp1252_asks_before_converting_to_utf8(desk):
    client, scripts, root_id = desk
    path = scripts / "ansi.rts"
    path.write_bytes(ANSI_SCRIPT)
    loaded, session = _open(client, root_id, "ansi.rts")
    edited = loaded["source_text"] + "// ✓ checked\n"
    resp = client.post(f"/api/sessions/{session['id']}/file/save", json={"source_text": edited}).json()
    assert resp == {"status": "needs_utf8", "chars": ["✓"], "encoding": "cp1252"}
    assert path.read_bytes() == ANSI_SCRIPT  # nothing written
    resp = client.post(f"/api/sessions/{session['id']}/file/save",
                       json={"source_text": edited, "convert_to_utf8": True}).json()
    assert resp["status"] == "saved"
    assert resp["session"]["origin_file"]["encoding"] == "utf-8"
    assert path.read_bytes() == edited.replace("\n", "\r\n").encode("utf-8")


def test_outside_edit_is_refused_then_keep_mine_or_load_theirs(desk):
    client, scripts, root_id = desk
    path = scripts / "trend.rts"
    path.write_text("Settings:\n    AccountSize: 100000\n", encoding="utf-8")
    loaded, session = _open(client, root_id, "trend.rts")
    sid = session["id"]
    path.write_text("Settings:\n    AccountSize: 5\n", encoding="utf-8")  # someone else saves

    status = client.get(f"/api/sessions/{sid}/file").json()
    assert status["state"] == "changed"
    assert status["disk_text"] == "Settings:\n    AccountSize: 5\n"

    mine = "Settings:\n    AccountSize: 7\n"
    resp = client.post(f"/api/sessions/{sid}/file/save", json={"source_text": mine}).json()
    assert resp == {"status": "changed_on_disk", "disk_text": "Settings:\n    AccountSize: 5\n"}
    assert "5" in path.read_text()

    diff = client.post(f"/api/sessions/{sid}/file/compare", json={"source_text": mine}).json()
    assert (diff["added"], diff["removed"]) == (1, 1)
    assert [line["op"] for line in diff["lines"]] == ["same", "del", "add"]

    theirs = client.post(f"/api/sessions/{sid}/file/reload").json()
    assert theirs["source_text"] == "Settings:\n    AccountSize: 5\n"
    assert client.get(f"/api/sessions/{sid}/file").json()["state"] == "same"

    path.write_text("Settings:\n    AccountSize: 6\n", encoding="utf-8")
    resp = client.post(f"/api/sessions/{sid}/file/save", json={"source_text": mine, "force": True}).json()
    assert resp["status"] == "saved"
    assert path.read_text() == mine


def test_save_needs_a_file_backed_rts_session(desk):
    client, _, _ = desk
    session = client.post("/api/sessions", json={"name": "pts", "source_text": "Portfolio: x\n"}).json()
    resp = client.post(f"/api/sessions/{session['id']}/file/save", json={"source_text": "x"})
    assert resp.status_code == 400


def test_a_clone_has_a_file_of_its_own(desk):
    client, scripts, root_id = desk
    (scripts / "trend.rts").write_bytes(ANSI_SCRIPT)
    loaded, session = _open(client, root_id, "trend.rts")
    typed = loaded["source_text"] + "// not saved yet\n"
    client.put(f"/api/sessions/{session['id']}/source", json={"source_text": typed, "source_format": "rts"})
    clones = [client.post(f"/api/sessions/{session['id']}/clone").json() for _ in range(2)]
    assert [Path(clone["origin_path"]) for clone in clones] == [scripts / "trend (copy).rts", scripts / "trend (copy 2).rts"]
    assert (scripts / "trend (copy).rts").read_bytes() == typed.replace("\n", "\r\n").encode("cp1252")  # as the original is written
    for clone in clones:
        assert client.get(f"/api/sessions/{clone['id']}/file").json()["state"] == "same"

    saved = client.post(f"/api/sessions/{clones[0]['id']}/file/save", json={"source_text": "Settings:\n    AccountSize: 5\n"})
    assert saved.json()["status"] == "saved"
    assert (scripts / "trend.rts").read_bytes() == ANSI_SCRIPT and "5" in (scripts / "trend (copy).rts").read_text()


def test_a_clone_without_a_place_for_its_file_says_so(desk):
    client, scripts, root_id = desk
    (scripts / "trend.rts").write_text("Settings:\n", encoding="utf-8")
    _, session = _open(client, root_id, "trend.rts")
    (scripts / "trend.rts").unlink()
    scripts.rmdir()
    resp = client.post(f"/api/sessions/{session['id']}/clone")
    assert resp.status_code == 500 and "Could not write a copy of" in resp.json()["detail"]
    assert len(client.get("/api/sessions").json()) == 1


def test_a_script_outside_the_library_opens_by_its_path(desk, tmp_path):
    client, _, _ = desk
    path = tmp_path / "elsewhere" / "mine.rts"
    path.parent.mkdir()
    path.write_bytes(ANSI_SCRIPT)
    loaded = client.get("/api/library/load", params={"path": str(path)}).json()
    assert loaded["origin_path"] == str(path) and "Stratégie" in loaded["source_text"]
    refused = {str(path.with_name("none.rts")): 404, "~no-such-user/mine.rts": 422, "mine.rts": 422, str(path.parent): 422}
    assert {name: client.get("/api/library/load", params={"path": name}).status_code for name in refused} == refused


def test_new_script_in_a_library_folder(desk):
    client, scripts, root_id = desk
    resp = client.post("/api/library/scripts", json={"root_id": root_id, "path": "ideas/new_one",
                                                      "source_text": "Settings:\n"})
    assert resp.status_code == 201
    body = resp.json()
    assert (scripts / "ideas" / "new_one.rts").read_text() == "Settings:\n"
    assert body["origin_path"] == str((scripts / "ideas" / "new_one.rts").resolve())
    assert body["origin_file"]["encoding"] == "utf-8"
    again = client.post("/api/library/scripts", json={"root_id": root_id, "path": "ideas/new_one.rts",
                                                       "source_text": "x"})
    assert again.status_code == 409
    escape = client.post("/api/library/scripts", json={"root_id": root_id, "path": "../out.rts",
                                                        "source_text": "x"})
    assert escape.status_code == 422
    builtin = client.post("/api/library/scripts", json={"root_id": "builtin", "path": "x.rts",
                                                         "source_text": "x"})
    assert builtin.status_code == 422


def test_check_returns_located_errors_without_note_paths(desk, tmp_path):
    client, scripts, _ = desk
    script = "Settings:\n    AccountSize: 100000\n\nStrategy: X\n    Side: Long\n"
    resp = client.post("/api/realtest/check", json={"source_text": script,
                                                    "path": str(scripts / "x.rts")}).json()
    assert resp["errors"] >= 1
    first = next(d for d in resp["diagnostics"] if d["severity"] == "error")
    assert first["line"] >= 1 and first["in_script"] is True
    assert all(d["severity"] in {"error", "warning"} for d in resp["diagnostics"])
    assert not any(d["message"].startswith("_portfolio") for d in resp["diagnostics"])
    # Without a file the check still runs on the text alone.
    inline = client.post("/api/realtest/check", json={"source_text": script}).json()
    assert inline["errors"] >= 1
    bad = client.post("/api/realtest/check", json={"source_text": script, "path": "relative.rts"})
    assert bad.status_code == 422


def test_check_lists_errors_before_warnings(desk):
    client, _, _ = desk
    script = ("Settings:\n    TestName: demo\nImport:\n    DataSource: Yahoo\n    IncludeList: SPY\n"
              "Strategy: A\n    Side: Long\n    EntrySetup: C > Fsat\n    Quantity: 1\n")
    found = client.post("/api/realtest/check", json={"source_text": script}).json()["diagnostics"]
    assert [row["severity"] for row in found] == ["error", "warning"]


def test_language_reference_comes_from_the_guide(desk):
    client, _, _ = desk
    ref = client.get("/api/realtest/language").json()
    sections = {s["name"] for s in ref["sections"]}
    assert {"Settings", "Strategy", "Data", "Import", "StatsGroup"} <= sections
    assert any(i["name"] == "EntrySetup" for i in ref["items"]["strategy"])
    assert any(i["name"] == "AccountSize" for i in ref["items"]["settings"])
    assert any(i["name"] == "CSVFile" for i in ref["items"]["import"])
    funcs = {f["name"]: f for f in ref["functions"]}
    assert "(" in funcs["MA"]["signature"] and "#Rank" in funcs and "Extern" in funcs
    assert any(f["name"] == "BarsHeld" for f in ref["fields"])


def test_check_locates_a_formula_the_parser_cannot_read(desk):
    client, scripts, _ = desk
    script = "Data:\n    Fast: MA(C, 2\n\nStrategy: X\n    Side: Long\n    EntrySetup: C > Fast\n"
    resp = client.post("/api/realtest/check", json={"source_text": script,
                                                    "path": str(scripts / "x.rts")}).json()
    assert resp["errors"] == 1
    (found,) = resp["diagnostics"]
    assert found["line"] == 2  # W1's -check locates it; the route's fallback no longer has to
    assert "ends too early" in found["message"]


def test_two_windows_older_buffer_cannot_overwrite_a_newer_save(desk):
    """Window A saves; window B, still on the file it loaded, is refused (no silent loss)."""
    client, scripts, root_id = desk
    path = scripts / "trend.rts"
    path.write_text("Settings:\n    AccountSize: 1\n", encoding="utf-8")
    loaded, session = _open(client, root_id, "trend.rts")
    sid, loaded_sha = session["id"], session["origin_file"]["sha256"]

    a = client.post(f"/api/sessions/{sid}/file/save", json={
        "source_text": "Settings:\n    AccountSize: 2\n", "base_sha": loaded_sha}).json()
    assert a["status"] == "saved"
    a_sha = a["session"]["origin_file"]["sha256"]

    # B still holds the file as loaded: its view is "changed", and its save is refused.
    status = client.get(f"/api/sessions/{sid}/file", params={"base_sha": loaded_sha}).json()
    assert status["state"] == "changed" and status["sha256"] == a_sha
    b = client.post(f"/api/sessions/{sid}/file/save", json={
        "source_text": "Settings:\n    AccountSize: 3\n", "base_sha": loaded_sha}).json()
    assert b == {"status": "changed_on_disk", "disk_text": "Settings:\n    AccountSize: 2\n"}
    assert "AccountSize: 2" in path.read_text()

    # A's own view moves on with its save; B moves on only by reloading.
    assert client.get(f"/api/sessions/{sid}/file", params={"base_sha": a_sha}).json()["state"] == "same"
    reloaded = client.post(f"/api/sessions/{sid}/file/reload").json()
    b = client.post(f"/api/sessions/{sid}/file/save", json={
        "source_text": "Settings:\n    AccountSize: 3\n", "base_sha": reloaded["origin_file"]["sha256"]}).json()
    assert b["status"] == "saved"


def test_session_without_file_record_keeps_the_files_ansi_and_crlf(desk, tmp_path):
    """Pre-v8 and agent-made sessions have no stamp: the file's own encoding and line ending stay."""
    client, scripts, _ = desk
    path = scripts / "ansi.rts"
    path.write_bytes(ANSI_SCRIPT)
    text = ANSI_SCRIPT.decode("cp1252").replace("\r\n", "\n")
    session = client.post("/api/sessions", json={
        "name": "legacy", "source_text": text, "source_format": "rts", "source_origin": "source",
        "origin_path": str(path)}).json()
    assert session["origin_file"] is None
    sid = session["id"]

    status = client.get(f"/api/sessions/{sid}/file").json()
    assert status["state"] == "same" and status["encoding"] == "cp1252"
    edited = text.replace("AccountSize: 100000", "AccountSize: 250000")
    resp = client.post(f"/api/sessions/{sid}/file/save",
                       json={"source_text": edited, "base_sha": status["sha256"]}).json()
    assert resp["status"] == "saved"
    assert path.read_bytes() == ANSI_SCRIPT.replace(b"AccountSize: 100000", b"AccountSize: 250000")

    # Keep mine on a record-less session: still cp1252 + CRLF, and still asks before UTF-8.
    path.write_bytes(ANSI_SCRIPT)
    session = client.post("/api/sessions", json={
        "name": "legacy2", "source_text": text, "source_format": "rts", "source_origin": "source",
        "origin_path": str(path)}).json()
    resp = client.post(f"/api/sessions/{session['id']}/file/save",
                       json={"source_text": edited + "// ✓\n", "force": True}).json()
    assert resp["status"] == "needs_utf8" and resp["chars"] == ["✓"]
    resp = client.post(f"/api/sessions/{session['id']}/file/save",
                       json={"source_text": edited, "force": True}).json()
    assert resp["status"] == "saved"
    assert path.read_bytes() == ANSI_SCRIPT.replace(b"AccountSize: 100000", b"AccountSize: 250000")


def test_language_reference_from_the_installed_guide(monkeypatch, tmp_path):
    """A wheel install has no docs/: the guide shipped beside photontest_mcp is used."""
    from photontest_mcp import script_tools
    from photondesk.services import rts_reference

    package = tmp_path / "site-packages/photontest_mcp"
    package.mkdir(parents=True)
    guide = Path(__file__).resolve().parents[3] / "docs/RTS_LANGUAGE.md"
    (package / "RTS_LANGUAGE.md").write_text(guide.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(script_tools, "__file__", str(package / "script_tools.py"))
    rts_reference.rts_reference.cache_clear()
    try:
        assert script_tools.language_guide_path() == package / "RTS_LANGUAGE.md"
        assert any(s["name"] == "Strategy" for s in rts_reference.rts_reference()["sections"])
        (package / "RTS_LANGUAGE.md").unlink()
        rts_reference.rts_reference.cache_clear()
        empty = rts_reference.rts_reference()
        assert empty["items"] == {"settings": [], "import": [], "strategy": [], "group": []}
        assert empty["sections"] == empty["functions"] == empty["fields"] == []
    finally:
        rts_reference.rts_reference.cache_clear()
