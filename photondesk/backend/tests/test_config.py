"""Tests for backend configuration env overrides."""

import importlib
from pathlib import Path


def test_data_dir_override(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_DATA_DIR", "/tmp/photondesk-data")
    monkeypatch.delenv("PHOTONDESK_DB_PATH", raising=False)

    import photondesk.config as config

    config = importlib.reload(config)
    assert config.DATA_DIR == Path("/tmp/photondesk-data")
    assert config.DB_PATH == Path("/tmp/photondesk-data/photondesk.db")


def test_db_path_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_DATA_DIR", "/tmp/photondesk-data")
    monkeypatch.setenv("PHOTONDESK_DB_PATH", "/tmp/custom.db")

    import photondesk.config as config

    config = importlib.reload(config)
    assert config.DATA_DIR == Path("/tmp/photondesk-data")
    assert config.DB_PATH == Path("/tmp/custom.db")


def test_tests_never_use_the_default_database():
    """B19: the test session's database lives under the temp dir, never the owner's."""
    import photondesk.main as main

    assert main.DB_PATH != Path.home() / ".local" / "share" / "photondesk" / "photondesk.db"
