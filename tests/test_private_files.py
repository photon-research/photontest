"""What PhotonTest saves about a user's work is readable by that user only, also what an older version wrote."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat
import tempfile

import pytest

from photontest import share
from photontest.app_services.domain.models import ResultModel, RunSpec
from photontest.app_services.services.result_store import ResultStore
from tests.test_photondesk_runtime_discovery import _use_desk_backend

pytestmark = pytest.mark.skipif(os.name == "nt", reason="on Windows the user folder's own rights decide")


@pytest.fixture(autouse=True)
def open_umask():
    before = os.umask(0o002)
    yield
    os.umask(before)


def _others(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode) & 0o077


def test_share_previews(monkeypatch, tmp_path):
    tmp_path = tmp_path / "temporary"
    tmp_path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    old = share.save_data({"title": "mine"})
    old.chmod(0o644)
    for path in (share.save_data({"title": "mine"}), share.save_card({"title": "mine"}, b"picture")):
        assert _others(path) == 0 and path.stat().st_size
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted({old.name, old.with_suffix(".png").name})


def test_a_preview_never_writes_through_a_link_somebody_left_there(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    mine = tmp_path / "mine.txt"
    mine.write_text("my notes")
    path = tmp_path / f"photontest-share-{share.digest({'title': 'x'})[:12]}.json"
    path.symlink_to(mine)
    assert share.save_data({"title": "x"}) == path and not path.is_symlink() and mine.read_text() == "my notes"


def test_the_apps_database(monkeypatch, tmp_path):
    _use_desk_backend(monkeypatch)
    from photondesk.db import get_connection, init_db

    database = tmp_path / "photondesk.db"
    for _ in range(2):
        init_db(database)
        with get_connection(database) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS t (x)")
            conn.execute("INSERT INTO t VALUES (1)")
            files = sorted(tmp_path.glob("photondesk.db*"))
            assert len(files) == 3 and not any(map(_others, files)), files  # with -wal and -shm
        conn.close()
        for file in tmp_path.glob("photondesk.db*"):  # as an older version left it
            file.chmod(0o664)


def test_saved_runs(tmp_path):
    tmp_path = tmp_path / "results"
    old = tmp_path / "artifacts" / "old"
    old.mkdir(parents=True)
    (old / "result.json").write_text("{}")
    sqlite3.connect(tmp_path / "runs.db").close()
    (tmp_path / "runs.db").touch()
    store = ResultStore(tmp_path)
    record = store.create_run(RunSpec(portfolio_name="p", data_source="d", start_date="2024-01-01", end_date="2024-02-01"))
    store.save_result(record.run_id, ResultModel(record.run_id, {}, [], {}, [], {}, []))
    assert _others(tmp_path / "runs.db") == _others(tmp_path / "artifacts") == 0  # nobody else gets into the folder
    assert store.load_result(record.run_id) is not None
    assert _others(tmp_path) != 0  # the folder around them is the user's own choice


def test_the_apps_script_history(monkeypatch, tmp_path):
    _use_desk_backend(monkeypatch)
    from photondesk.services import script_history

    monkeypatch.setattr(script_history, "HISTORY_DIR", tmp_path / "desk")
    script = tmp_path / "scripts" / "mine.rts"
    script.parent.mkdir()
    for text in ("Strategy: A\n", "Strategy: B\n"):
        script.write_text(text)
        script_history.record_quietly(script, "desk", roots=[script.parent])
        repo = script_history._repo_path(script.parent)
        assert repo.is_dir() and _others(repo) == 0
        repo.chmod(0o775)
    assert _others(script) != 0
